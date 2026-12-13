"""Train our networks.

    python train.py convnext_fold0 --data DATA_FOLDER --output OUTPUT_FOLDER      one network
    python train.py convnext resnet50_context --data ... --output ...             all five networks of both architectures

With several GPUs, one network is trained on each GPU at a time. Every finished network is stored as ``<network>.pth``, and
finished networks are skipped when the command is repeated. README.md describes the training.
"""

import argparse
import hashlib
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for repeatable results on the GPU

import numpy as np
import pandas as pd
import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inference"))  # the networks are defined there
from augmentation import augment
from losses import total_loss, validation_errors, validation_score
from networks import build_network
from settings import ARCHITECTURES, FOLDS, NETWORKS
from training_data import TrainingData, load_info

BATCH_SIZE = 16
LEARNING_RATE, FINAL_LEARNING_RATE = 3e-4, 0.02 * 3e-4
WEIGHT_DECAY, MAX_GRADIENT_NORM = 0.01, 1.0
PATIENCE, STOP_AFTER = 8, 0.6  # stop after 8 epochs without improvement, counted only after 60 % of the epochs
N_WORKERS = 2  # processes that load the data of one network

# Epochs for fold0 to fold3 and for the network trained on all images. The latter has no validation images; its number of epochs is the mean of the best
# epochs of the four folds. For resnet50_context, the epochs of the folds were set so that the session ended within 11 hours.
EPOCHS = {"convnext": (40, 40, 40, 40, 34), "convnext_context": (40, 40, 40, 40, 28), "resnet50_context": (55, 51, 52, 52, 49),
          "convnext_segmentation": (40, 40, 40, 40, 28), "resnet34_segmentation": (40, 40, 40, 40, 30)}
CONSTANT_EPOCHS = {"resnet50_context": 3}  # the learning rate stays at its maximum until the end of this epoch, default: 1 (end of the warm-up)
SELECT_BY_SCORE = ("convnext", "convnext_context")  # best epoch by ``validation_score``, for all others by the validation loss

# SHA-256 of the pretrained encoders from timm (all values of the state dict, sorted by name)
ENCODERS = {"convnext_nano.in12k_ft_in1k": "b367ee1af79110a0571b9fd12c9841c30e009f2d38a4cb102b47600f47846f6a",
            "resnet50.a1_in1k": "97e71d08a6c5412881f6cb8bbeb6f74f343a86aa4180dad0f50444634f2b7595",
            "resnet34.a1_in1k": "75e58d49cb0831334d727bd50f6f83e0ea3fa60fe22651a9154295f4d7315105"}


def checksum(state):
    return hashlib.sha256(b"".join(state[k].cpu().numpy().tobytes() for k in sorted(state))).hexdigest()


def prepare_encoder(name, folder):
    """Download the pretrained encoder once and store it for the training processes."""
    path = folder / f"{name}.pth"
    if not path.exists():
        state = timm.create_model(name, pretrained=True, features_only=True, in_chans=1).state_dict()
        if checksum(state) != ENCODERS[name]:
            sys.exit(f"The pretrained weights of {name} differ from those that we used.")
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(state, path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


def order_generator(seed, n_images):
    """Random generator for the order of the images in one epoch.

    The progress bar of our original runs opened the data loader twice, so that the order came from the second draw. The first draw is
    repeated here to obtain the same weights (docs/reproduction.md).
    """
    generator = torch.Generator().manual_seed(seed)
    torch.empty((), dtype=torch.int64).random_(generator=generator)  # the seed that a data loader draws for its processes
    torch.randperm(n_images, generator=generator)
    return generator


def learning_rate(step, steps_per_epoch, epochs, constant_epochs):
    """Factor of the learning rate: linear increase during the first epoch, constant part, cosine decay."""
    if step < steps_per_epoch:
        return 0.01 + 0.99 * step / steps_per_epoch
    start = constant_epochs * steps_per_epoch
    if step < start:
        return 1.0
    progress = min(1.0, (step - start) / max(1, epochs * steps_per_epoch - start))
    low = FINAL_LEARNING_RATE / LEARNING_RATE
    return low + (1 - low) * 0.5 * (1 + math.cos(math.pi * progress))


def to_gpu(batch):
    return {name: value.cuda(non_blocking=True) for name, value in batch.items()}


def run_network(network, image):
    with torch.autocast("cuda", dtype=torch.float16):
        return network(image.contiguous(memory_format=torch.channels_last))


@torch.no_grad()
def validate(network, loader, task):
    """Mean validation loss, and for direct networks the mean errors and the score."""
    network.eval()
    losses, errors = [], []
    for batch in loader:
        batch = to_gpu(batch)
        output = run_network(network, batch["image"])
        losses += [total_loss(output, batch, task)[0].item()] * len(batch["image"])
        if task == "direct":
            errors.append(pd.DataFrame({name: values.cpu().numpy() for name, values in validation_errors(output, batch).items()}))
    result = {"validation_loss": float(np.mean(losses))}
    if errors:
        errors = pd.concat(errors).mean()
        result |= {**errors, "validation_score": validation_score(errors)}
    return result


def train(name, data_folder, output_folder, epochs=None, batch_size=BATCH_SIZE):
    """Train one network and store the weights of its best epoch."""
    architecture, fold = name.rsplit("_", 1)
    config, fold_number = ARCHITECTURES[architecture], FOLDS.index(fold)
    epochs = epochs or EPOCHS[architecture][fold_number]
    task, on_all = config["task"], fold == "full"
    set_seed(0 if on_all else 1000 * (fold_number + 1))

    folds = load_info(data_folder).fold
    images = TrainingData(data_folder, folds.index if on_all else folds.index[folds != fold_number], task, augment=True)
    if len(images) < batch_size:
        raise ValueError(f"{name}: {len(images)} training images are fewer than one batch ({batch_size})")
    if not on_all and not (folds == fold_number).any():
        raise ValueError(f"{name}: no image belongs to fold {fold_number}, so there is nothing to validate with")
    loader_options = dict(batch_size=batch_size, num_workers=N_WORKERS, pin_memory=True)
    validation = None if on_all else torch.utils.data.DataLoader(
        TrainingData(data_folder, folds.index[folds == fold_number], task, augment=False), **loader_options)

    network = build_network(config, pretrained=True).cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(network.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = len(images) // batch_size
    constant = CONSTANT_EPOCHS.get(architecture, 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate(step, steps_per_epoch, epochs, constant))
    scaler = torch.amp.GradScaler("cuda")

    history, best, best_epoch, without_improvement = [], np.inf, 0, 0
    unfinished = output_folder / f"{name}_unfinished.pth"
    unfinished.unlink(missing_ok=True)  # of an interrupted run
    for epoch in range(1, epochs + 1):
        start, losses = time.time(), []
        network.train()
        images.epoch = epoch - 1
        loader = torch.utils.data.DataLoader(images, shuffle=True, drop_last=True, generator=order_generator(epoch - 1, len(images)), **loader_options)
        for batch in loader:
            batch = augment(to_gpu(batch))
            output = run_network(network, batch["image"])
            main, loss = total_loss(output, batch, task)
            if torch.isfinite(loss):  # a step without a finite loss is left out
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(network.parameters(), MAX_GRADIENT_NORM)
                scaler.step(optimizer)
                scaler.update()
                losses.append(main.item())
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
        if not losses:
            raise RuntimeError("no step of this epoch had a finite loss; GeForce GTX 16 cards, for example, fail in half precision")

        row = {"epoch": epoch, "learning_rate": scheduler.get_last_lr()[0], "training_loss": np.mean(losses)}
        if validation is not None:
            row |= validate(network, validation, task)
            criterion = row["validation_score" if architecture in SELECT_BY_SCORE else "validation_loss"]
            if criterion < best:
                best, best_epoch, without_improvement = criterion, epoch, 0
                torch.save(network.state_dict(), unfinished)
            elif epoch > math.ceil(STOP_AFTER * epochs):
                without_improvement += 1
        history.append(row | {"seconds": time.time() - start})
        pd.DataFrame(history).to_csv(output_folder / f"{name}_history.csv", index=False)
        print(name, ", ".join(f"{key} {value:.4g}" for key, value in history[-1].items()), flush=True)
        if without_improvement >= PATIENCE:
            break

    if validation is None:
        best_epoch = epochs
        torch.save(network.state_dict(), unfinished)
    elif best_epoch == 0:
        raise RuntimeError(f"{name}: the validation gave no finite result in any epoch")
    os.replace(unfinished, output_folder / f"{name}.pth")
    print(f"{name}: finished, weights of epoch {best_epoch}", flush=True)


def train_all(names, data_folder, output_folder):
    """Train the networks that are not finished yet, one per GPU at a time, each in its own process with its own log file."""
    output_folder = Path(output_folder).resolve()
    output_folder.mkdir(parents=True, exist_ok=True)
    waiting = [name for name in names if not (output_folder / f"{name}.pth").exists()]
    encoder_folder = output_folder / "encoders"
    for encoder in {ARCHITECTURES[name.rsplit("_", 1)[0]]["encoder"] for name in waiting}:
        prepare_encoder(encoder, encoder_folder)

    running, failed = {}, []
    while waiting or running:
        for gpu in range(torch.cuda.device_count()):
            if gpu not in running and waiting:
                name = waiting.pop(0)
                command = [sys.executable, __file__, name, "--data", str(Path(data_folder).resolve()), "--output", str(output_folder), "--this-process"]
                environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "ENCODER_DIR": str(encoder_folder)}
                with open(output_folder / f"{name}.log", "w") as log:
                    running[gpu] = name, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
                print(f"{time.strftime('%H:%M')} {name} started on GPU {gpu}", flush=True)
        time.sleep(10)
        for gpu, (name, process) in list(running.items()):
            if process.poll() is not None:
                del running[gpu]
                print(f"{time.strftime('%H:%M')} {name} " + ("finished" if process.returncode == 0 else f"failed, see {name}.log"), flush=True)
                failed += [name] if process.returncode else []
    if failed:
        sys.exit("These networks failed: " + ", ".join(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("names", nargs="+", choices=[*ARCHITECTURES, *NETWORKS], metavar="NAME",
                        help="network, e.g. convnext_fold0, or architecture for all of its five networks: " + ", ".join(ARCHITECTURES))
    parser.add_argument("--data", type=Path, required=True, help="training data written by dataset/build_dataset.py")
    parser.add_argument("--output", type=Path, required=True, help="folder for weights, histories and logs")
    parser.add_argument("--this-process", action="store_true", help=argparse.SUPPRESS)  # used by train_all
    arguments = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("training needs an NVIDIA GPU")
    if arguments.this_process:
        train(arguments.names[0], arguments.data, arguments.output)
    else:
        # all first folds, then all second folds, ...
        chosen = [n for fold in FOLDS for n in NETWORKS if n.endswith(fold) and (n in arguments.names or n.rsplit("_", 1)[0] in arguments.names)]
        train_all(chosen, arguments.data, arguments.output)


if __name__ == "__main__":
    main()
