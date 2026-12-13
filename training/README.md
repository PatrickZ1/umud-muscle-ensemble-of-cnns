# Training of our networks

Our 25 networks are five architectures, each trained on four cross-validation folds and once on all images. Three Kaggle notebooks repeat the sessions in which they were trained:

| notebook | networks | duration on two Tesla T4 |
|---|---|---|
| [train_direct_convnext.ipynb](train_direct_convnext.ipynb) | `convnext`, `convnext_context` | 10.6 h |
| [train_direct_resnet50.ipynb](train_direct_resnet50.ipynb) | `resnet50_context` | 11.0 h |
| [train_segmentation.ipynb](train_segmentation.ipynb) | `convnext_segmentation`, `resnet34_segmentation` | 9.8 h |

The finished weights are part of our [Kaggle model](https://www.kaggle.com/models/patrickaiforfun/umud-muscle-ensemble-of-cnns), so the training is not needed to reproduce the submission. The networks and their losses are explained in [docs/networks.md](../docs/networks.md), the training targets in [docs/training_targets.md](../docs/training_targets.md).

## Running the training

On Kaggle, each notebook states which accelerator and which dataset it needs. On another computer with an NVIDIA GPU, install `requirements.txt` from the top folder and start the script directly, for one network or for all five networks of an architecture. `requirements.txt` has the versions for the inference, which also work here; for a repetition of our training, see [Repeatability](#repeatability). The training data have to be [built](../dataset/README.md) or [downloaded](https://www.kaggle.com/datasets/patrickaiforfun/umud-muscle-cleaned-training-dataset-and-labels) before; `--data` is their folder.

```
cd training
python train.py convnext_fold0 --data ../dataset/training_data --output networks
python train.py resnet50_context --data ../dataset/training_data --output networks
```

If there are several GPUs, one network is trained on each of them at a time. One network takes 1.5 to 3.5 hours on a Tesla T4 and needs 8 to 13 GB of GPU memory. For every network, the output folder contains the weights of its best epoch, or of the last epoch if it is trained on all images (`.pth`), the losses and validation errors of all epochs (`_history.csv`) and a log file. Finished networks are skipped when the command is repeated; an interrupted network starts again from its first epoch. The training uses half precision, in which GeForce GTX 16 cards do not give finite values.

To use retrained networks for inference, copy the weights to `weights/` and replace their sizes and checksums in `inference/weights.csv`. The measurements then change, and the result differs from our submission. [docs/extending.md](../docs/extending.md) describes the training with own labels, a new fit of the ensemble, and how to add a network.

## Settings

All networks were trained with the same settings:

| | |
|---|---|
| input | region of interest, 512 × 512 px, one grey channel |
| encoder | pretrained on ImageNet (timm: `convnext_nano.in12k_ft_in1k`, `resnet50.a1_in1k`, `resnet34.a1_in1k`), checksums are compared after the download |
| optimiser | AdamW ([Loshchilov & Hutter, 2019](../docs/WRITEUP.md#references)), learning rate 3 · 10⁻⁴, weight decay 0.01, batches of 16 images, gradient norm limited to 1 |
| learning rate | rises linearly during the first epoch, then falls along a cosine to 2 % of its maximum; constant until the end of the third epoch for `resnet50_context` |
| epochs | 40 per fold, 51 to 55 for `resnet50_context` |
| early stopping | after 8 epochs without improvement; only epochs after the first 60 % are counted |

In the cross-validation, the weights of the best epoch are kept. For `convnext` and `convnext_context`, this is the epoch with the lowest validation score (the mean of two direction errors divided by 6°, and of the edge and the thickness error divided by 3 mm), for the others the epoch with the lowest validation loss. The networks trained on all images have no validation; their number of epochs is the mean of the best epochs of the four folds. For `resnet50_context`, the number of epochs per fold was set during the run so that the session ended within the time limit of Kaggle; `train.py` contains the resulting numbers.

## Results of our training

| network | measure | fold0 | fold1 | fold2 | fold3 |
|---|---|---|---|---|---|
| `convnext` | validation score | 0.198 (40) | 0.246 (32) | 0.194 (38) | 0.179 (24) |
| `convnext_context` | validation score | 0.199 (28) | 0.259 (32) | 0.199 (28) | 0.199 (22) |
| `resnet50_context` | validation loss | −1.407 (55) | −1.509 (48) | −1.946 (44) | −1.746 (50) |
| `convnext_segmentation` | validation loss | 0.162 (40) | 0.467 (11) | 0.183 (37) | 0.234 (25) |
| `resnet34_segmentation` | validation loss | 0.173 (34) | 0.479 (25) | 0.189 (32) | 0.258 (30) |

The best epoch is given in brackets. Losses of direct and segmentation networks cannot be compared with each other; the loss of the direct networks contains a logarithmic likelihood and can be negative.

## Repeatability

Seeds, folds, the order of the images and all random changes of the images are fixed, and only deterministic GPU operations are used. The sessions ran with torch 2.11.0 (CUDA 13.0), timm 1.0.30, numpy 2.1.3 and pandas 2.3.3 on Tesla T4 GPUs. The code here is a shortened version of the code of these sessions. As the complete training takes too long (about 31 hours for the three notebooks), we have not repeated it with this version, so the exact reproducibility of the training is not proven. However, we tested the code against the original version on a small part of the data: start weights, learning rates, samples and losses agree, and after the first two epochs in full precision, the weights are identical for all five architectures. As a further check, the first epoch is repeated with the Kaggle notebooks and all training data, and its losses and validation errors are compared with those of the original runs. We are therefore confident that these scripts closely reproduce the networks that we used.
