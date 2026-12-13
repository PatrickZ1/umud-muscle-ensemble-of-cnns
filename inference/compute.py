"""Run all networks and measurement algorithms on a list of images.

Each network predicts in the main process while worker processes measure the previous predictions. The measurements of one network
on one image are stored as a small JSON file in ``output/cache``. The file name is derived from the content of the image, its row in
the image table and the weights, so a repeated run continues where the last one stopped, and changed inputs are computed again.
"""

import json
import multiprocessing
import os
import signal
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits
from tqdm import tqdm

import dl_track
import public_resnet34
from measure import JOINT_FAILURE_ARCHITECTURES, SQUARE_PIXEL_ARCHITECTURES, TEXTURE_NETWORKS, measure_direct, measure_segmentation
from pool import ARC_NETWORKS, measured_columns
from settings import CACHE, NETWORKS, RESNET34_SETS, WEIGHTS
from weights import dl_track_files, network_file, resnet34_files, weight_key

WORKERS = min(8, max(1, (os.cpu_count() or 2) // 2))
# rough seconds per image on a GTX 1660 Ti with 4 cores, for the estimate of the run time
SECONDS = {"direct": 2.0, "segmentation": 1.1, "resnet34": 0.1, "dl_track": 12.0}


# ---------------------------------------------------------------------------------------------- measurement in the worker processes
def _measure_own(prediction, image, network):
    architecture = network.rsplit("_", 1)[0]
    square_pixel_flags = architecture in SQUARE_PIXEL_ARCHITECTURES
    if NETWORKS[network]["task"] == "segmentation":
        return measure_segmentation(prediction, image, square_pixel_flags)
    return measure_direct(prediction, image, use_texture=network in TEXTURE_NETWORKS, use_arc=network in ARC_NETWORKS,
                          square_pixel_flags=square_pixel_flags, joint_failure=architecture in JOINT_FAILURE_ARCHITECTURES)


def _measure_resnet34(prediction, image, name):
    return public_resnet34.measure_image_maps(*prediction, image.px_per_cm, image.pixel_aspect)


def _measure_dl_track(prediction, image, name):
    return dl_track.measure_image_maps(*prediction, image.px_per_cm, image.pixel_aspect, image.roi)


def _ignore_interrupt():
    """Ctrl+C is handled by the main process only."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _worker(measure, prediction, image, name):
    with threadpool_limits(1):
        return measure(prediction, image, name)


# ---------------------------------------------------------------------------------------------- models
class _Model:
    """``load()`` returns the prediction function; ``measure`` runs in a worker process."""

    def __init__(self, name, kind, files, measure, load):
        self.name, self.kind, self.measure, self.load = name, kind, measure, load
        self.folder = CACHE / f"{name}_{weight_key(*files)}"

    def cache_file(self, image):
        return self.folder / f"{image.key}.json"


def _models(device):
    def own(network):
        def load():
            from predict import Predictor

            predictor = Predictor(network, WEIGHTS / network_file(network), device)
            return lambda image: predictor(image.network_input, image.valid, image.seed)

        return _Model(network, NETWORKS[network]["task"], [network_file(network)], _measure_own, load)

    def resnet34(name):
        files = resnet34_files(name)

        def load():
            networks = public_resnet34.load_networks([WEIGHTS / f for f in files], device)
            return lambda image: (*public_resnet34.predict_maps(networks, image.path, name, device), public_resnet34.read_grey(image.path))

        return _Model(f"resnet34_{name}", "resnet34", files, _measure_resnet34, load)

    def load_dl_track():
        networks = dl_track.load_networks(WEIGHTS)
        return lambda image: dl_track.predict_maps(networks, image.path)

    return [*map(own, NETWORKS), *map(resnet34, RESNET34_SETS), _Model("dl_track", "dl_track", dl_track_files(), _measure_dl_track, load_dl_track)]


def estimate_hours(images):
    """Rough run time for everything that is not in the cache."""
    return sum(SECONDS[model.kind] * sum(not model.cache_file(image).exists() for image in images) for model in _models(None)) / 3600


# ---------------------------------------------------------------------------------------------- main loop
def _store(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record))
    temporary.replace(path)  # an interrupted run never leaves an incomplete file


def _run_model(model, title, images, workers, errors):
    """Records of all images, None where the computation raised an error."""
    records = [json.loads(p.read_text()) if (p := model.cache_file(image)).exists() else None for image in images]
    todo = [i for i, record in enumerate(records) if record is None]
    with tqdm(total=len(images), initial=len(images) - len(todo), desc=title, unit="image", dynamic_ncols=True) as bar:
        if not todo:
            return records
        predict, running = model.load(), deque()

        def finish_first():
            i, future = running.popleft()
            try:
                records[i] = future.result()
                _store(model.cache_file(images[i]), records[i])
            except Exception as error:  # the other images are still computed; run_inference.py lists the errors at the end
                errors.append((images[i].name, model.name, repr(error)))
            bar.update()

        for i in todo:
            try:
                prediction = predict(images[i])
            except Exception as error:
                errors.append((images[i].name, model.name, repr(error)))
                bar.update()
                continue
            running.append((i, workers.submit(_worker, model.measure, prediction, images[i], model.name)))
            while len(running) >= 2 * WORKERS:  # keep few predictions in memory
                finish_first()
        while running:
            finish_first()
    return records


def compute_measurements(images, device):
    """({column: (N, 3)}, errors). Failed measurements are NaN; errors are (image, network, message)."""
    records, errors, models = {}, [], _models(device)
    with ProcessPoolExecutor(WORKERS, multiprocessing.get_context("spawn"), _ignore_interrupt) as workers:
        try:
            for k, model in enumerate(models, 1):
                records[model.name] = _run_model(model, f"{k:2d}/{len(models)} {model.name}", images, workers, errors)
        except KeyboardInterrupt:
            workers.shutdown(cancel_futures=True)
            raise

    measured = {}
    for column in measured_columns():  # "<network>/<algorithm>" or "dl_track_<network>_<measurement>"
        model, key = ("dl_track", column) if column.startswith("dl_track") else column.split("/")
        measured[column] = np.array([record[key] if record else [np.nan] * 3 for record in records[model]], float)
    empty = dict(pa=np.nan, fl=np.nan, mt=np.nan, texture_pa=np.nan, fascicles=[])
    sets = {name: [record or empty for record in records[f"resnet34_{name}"]] for name in RESNET34_SETS}
    measured.update(public_resnet34.combine(sets, public_resnet34.video_groups([image.path for image in images])))
    return measured, errors
