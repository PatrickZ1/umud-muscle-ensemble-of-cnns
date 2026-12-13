# Training data

`build_dataset.py` turns the original challenge download into the data on which our networks were trained: 2470 images with the inner edges of both aponeuroses, a dense field of the fascicle direction, and segmentation targets. The finished data are also available as a [Kaggle dataset](https://www.kaggle.com/datasets/patrickaiforfun/umud-muscle-cleaned-training-dataset-and-labels), so the build is only needed to check or change them. How the targets are computed and why they have this form is described in [docs/training_targets.md](../docs/training_targets.md).

## Building the data

1. Download the data of the [challenge](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data) and create the folder `dataset/original/` and extract them into it, so that it contains `apo_imgs_v1/`, `apo_masks_v1/`, `fasc_imgs_v1/` and `fasc_masks_v1/`, each with its sub-folder as in the download. The test images are not used.
2. Install the packages and start the script:

```
cd dataset
pip install -r requirements.txt
python build_dataset.py
```

The diffusion of the fascicle directions needs an NVIDIA GPU and CuPy; `requirements.txt` names the package for CUDA 13; for CUDA 12, replace it by `cupy-cuda12x`. The build takes about one hour. After an interruption the same command continues with the unfinished samples. The result is in `training_data/`; the folder `samples/` only serves the continuation and can be deleted afterwards. The download is not changed.

To build training data from your own images and labels instead, see [docs/extending.md](../docs/extending.md#training-with-own-labels).

## From files to samples

The download has two sets that were labelled separately: 1048 images with a mask of the aponeuroses, and 2761 images with a mask of some fascicles. They have independent file numbers, although many images occur in both sets or several times in the fascicle set. If such copies were treated as different images, the same image could have contradicting or missing labels. `select_samples.py` therefore joins all files that show the same image.

Two files are regarded as the same image if the mean absolute difference of their grey values is at most 0.7 (on a scale of 0 to 255). Copies that were only compressed again differ by up to 0.65, consecutive frames of a video by at least 0.75; the latter remain separate samples. 426 images of the fascicle set are mirrored copies of an image of the aponeurosis set. They are flipped back together with their masks, so that both sets have the orientation of the aponeurosis set.

This gives 1027 samples with an aponeurosis mask, part of them also with fascicle masks, and 1443 samples that only have fascicle masks. Their ids are `a` or `f` followed by the number of the first file.

## Manual corrections and additions

All of our manual work on the labels is in `manual/`:

| file or folder | content |
|---|---|
| `excluded_images.csv` | files that are left out: 543 fascicle files whose image and mask are identical to another file, and 21 aponeurosis files that are duplicates or have wrong labels |
| `aponeurosis_masks/` | 12 corrected masks: gaps closed, missing aponeuroses added, fascicles that had been drawn into the mask removed |
| `fascicle_masks/` | 54 corrected masks: in most of them a second layer of fascicles was removed, in the others missing fascicles were added, or artefacts and touching lines removed |
| `annotations/` | lines that we drew with the [labelling tool](labelling_tool/README.md), one JSON file per image |
| `replaced_aponeurosis_masks.csv` | 8 samples for which our aponeurosis lines are used although a mask exists, because the two differ at the deep aponeurosis and we judged the lines to be right |

The 1443 samples of the fascicle set have no label of the aponeuroses. For each of them we drew the inner edges of both aponeuroses. We also drew 844 straight fascicle segments on 53 images, most of which had no fascicle mask. In videos, a part of the aponeurosis lines was copied from the previous frame or tracked from it. An annotation file can belong to an image that was later joined with another one; in this case the table `sources.csv` shows where it is used.

## Screen layouts

The images are screenshots of several ultrasound devices with different settings. `device_layouts.py` recognises the layout of a screen from the image size and a few pixels, and returns the region of interest and the scale. We measured both once per layout, the scale on the ruler of the screen. Three scales are assumptions: one layout has no ruler, and the rulers of two others have no numbers, so we took the distance of their large ticks as 1 cm. The pixels of all training images are treated as square; a different pixel size along x and y is only corrected in the measurements ([docs/image_geometry.md](../docs/image_geometry.md)).

Layouts of the same device form a family. The four folds of the cross-validation are made of whole families, so that each validation fold contains only devices that the network has not seen.

## Format of the result

All arrays refer to the region of interest, scaled to 512 × 512 px with its aspect ratio kept and black margins added. `info.csv` gives the order of the samples in the arrays.

| file | content |
|---|---|
| `images.npy` | grey values, (2470, 512, 512), 8 bit |
| `valid.npy` | pixels inside the region of interest (not margin), packed to single bits along the rows |
| `edges.npy` | row of the superficial and of the deep inner edge in every column, (2470, 2, 512), NaN without label |
| `fascicle_angle.npy` | fascicle direction in every pixel, (2038, 512, 512), only for samples with fascicle labels; 0 to 65535 stands for −90° to 90° |
| `fascicle_kappa.npy` | concentration κ of this direction, i.e. how reliable it is, same shape, half precision |
| `segmentation/<id>.npz` | `aponeurosis` and `aponeurosis_weight` (superficial and deep; 0 to 255 stands for 0 to 1), `fascicle` (centre lines, 0 to 255) and `fascicle_class` (1: near a labelled fascicle, 2: no label, but there may be an unlabelled fascicle, 3: outside the muscle or on an aponeurosis, 0: not used) |
| `info.csv` | layout, device family, fold, image size, region of interest, scale and number of labels of each sample; `fascicle_row` is its row in the two fascicle arrays, −1 without fascicle labels |
| `sources.csv` | image, masks and annotation files from which each sample was made |

## Licence

The images and masks come from the challenge (Ritsche et al.) and are licensed under CC BY-NC-SA 4.0. The corrected masks, our annotations and the resulting training data have the same licence, see [LICENSE-DATA](../LICENSE-DATA).
