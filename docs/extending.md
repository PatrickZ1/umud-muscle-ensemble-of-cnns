# Own data, networks and algorithms

The stored ensemble, the cached measurements and the order of the columns belong to the submitted file. This page describes how to use and change the code without losing the possibility to reproduce it. All commands on this page are started from the top folder of the repository. Names such as `my_images` are examples for your own files and folders there; git ignores everything in the top folder that starts with `my_`.

## Measuring and evaluating own images

```
python run_inference.py --images my_images --output my_output
python evaluate.py my_output/predictions.csv my_reference.csv --groups my_output/image_info.csv
```

The folder of the images contains the images and, for unknown screen layouts, the table `image_info.csv` ([README.md](../README.md#screen-layouts-and-other-images)). With `--output`, each run can have its own results. The cache always stays in `output/cache/`; it depends on the content of the images and can be used by all runs.

`evaluate.py` compares predictions with your own reference measurements. Both are tables with the columns `image_id`, `pa_deg`, `fl_mm` and `mt_mm`. The [editor of the reference annotations](../reference_annotations/README.md#annotating-new-images) makes such measurements: it writes them to `reference_annotations/my_annotations/measurements.csv`, which can be used in place of `my_reference.csv`. `evaluate.py` prints the score of the challenge, and for each variable the mean absolute error, the mean error, the standard deviation of the error and the correlation.

## Fitting the ensemble to own measurements

```
python run_inference.py --fit-ensemble --reference my_reference.csv --images my_images --output my_output
python run_inference.py --ensemble my_output/refit/ensemble.json --images new_images --output new_output
```

The first command needs PA, FL and MT of every image in the folder and fits the weights and corrections of [ensemble.md](ensemble.md) to them. The second one applies the result to other images.

* **Groups.** Every group has its own slope and offset, so the fit needs a group for every image. The rule in the [README](../README.md#screen-layouts-and-other-images), by which images of other devices get the group `unknown`, applies to the stored ensemble, whose letters stand for the devices of the challenge. In your own fit, the letters stand for your devices: give every device one of the letters `B` to `E` in `image_info.csv`. (`A` also works, but changes the measurement `traced_long_fit`.)
* **New images.** Use the same letter for the same device when you apply your ensemble. Groups without images in the fit keep the slope 1 and the offset 0, so their images are not corrected. Images with the group `unknown` get the mean of the corrections of all five groups, including those without images. After a fit to a single group, this is only a fifth of its correction.
* **Failed measurements.** An image in which no measurement of a variable succeeded is left out of the fit of this variable, and the script lists it.
* **Number of images.** The fit has up to 128 weights for PA, 175 for FL and 86 for MT. With few images, it adapts to the errors of the reference. The reported distance is that of the fitted images; the accuracy for other images can only be measured with images, and preferably subjects, that were not used in the fit.

## Training with own labels

1. Draw the labels with the [labelling tool](../dataset/labelling_tool/README.md): two aponeuroses in every image, and fascicles in as many as possible.
2. Write the table `my_table.csv` with the scale, the region of interest and the fold of every image ([example](#the-two-image-tables)).
3. Build the training data and train:

```
python dataset/labelling_tool/label_images.py my_images my_labels
python dataset/build_own_dataset.py my_images my_labels my_table.csv my_training_data
python training/train.py convnext --data my_training_data --output my_networks
```

The first command belongs to step 1. The second script needs an NVIDIA GPU and the packages in `dataset/requirements.txt`. As in our training data, all pixels are treated as square; images with another pixel aspect have to be scaled before they are labelled. Each of the four folds needs at least one image with labelled fascicles, because the fold that is left out is used for the validation, and at least 16 images have to remain for the training; the script checks both. The settings of the training, such as the number of epochs, were chosen for 2470 images.

### The two image tables

Inference and training use similar tables, but not the same columns:

| column | inference: `my_images/image_info.csv` | training: `my_table.csv` |
|---|---|---|
| `image_name`, `px_per_cm`, `roi_left`, `roi_top`, `roi_right`, `roi_bottom` | required | required |
| `pixel_aspect` | required | not used, all pixels are treated as square |
| `group` | required, `A` to `E` or `unknown` | not used |
| `checked` | required, `yes` | not used |
| `fold` | not used | required, 0 to 3 |
| rows | only images with an unknown screen layout or corrected values | all images of the training |

Example for the inference (the columns are explained in the [README](../README.md#screen-layouts-and-other-images)):

```
image_name,px_per_cm,pixel_aspect,roi_left,roi_top,roi_right,roi_bottom,group,checked
scan_01.png,148.2,0.9073,170,42,1030,798,A,yes
scan_02.png,112.5,1,60,35,820,610,unknown,yes
```

Example for the training:

```
image_name,px_per_cm,roi_left,roi_top,roi_right,roi_bottom,fold
subject1_01.png,148.2,170,42,1030,798,0
subject1_02.png,148.2,170,42,1030,798,0
subject2_01.png,112.5,60,35,820,610,1
subject3_01.png,112.5,60,35,820,610,2
subject4_01.png,126,162,91,1038,696,3
```

The folds divide the images for the cross-validation. Images of the same device, or at least of the same subject, should have the same fold. Both programs ignore additional columns, so one table with all columns can be used for both. If `run_inference.py` has already measured the images, `my_output/image_info.csv` contains all values except the fold: copy it to `my_table.csv` and add the column `fold`.

### Using the networks

To use the networks for inference, put the weights into `weights/` and replace their sizes and SHA-256 checksums in `inference/weights.csv`. The stored ensemble was fitted to our networks, so it has to be fitted again as described above.

## Adding a network

1. Add the architecture to `ARCHITECTURES` in [`inference/settings.py`](../inference/settings.py). Its five networks and their columns are then part of the pool. The outdated rules for failed measurements, which are only kept for the reproduction ([reproduction.md](reproduction.md)), do not apply to them. For the training, add its epochs to `EPOCHS` in [`training/train.py`](../training/train.py) and, for a new encoder, the checksum of its pretrained weights to `ENCODERS`.
2. Put the weights into `weights/` and add a row for each file to `inference/weights.csv`.

Only the new networks are computed; the cached measurements of the others stay valid. A stored ensemble uses the columns to which it was fitted, so it can still be applied. However, nine of its columns derive PA from the median of FL and MT over all networks ([extraction.md](extraction.md)), which then includes the new ones, so the predictions change slightly. A new fit gives the new columns their weights.

## Adding an algorithm

1. Add the measurement to `_direct_results` or `_segmentation_results` in [`inference/measure.py`](../inference/measure.py), and its name with the variables that it measures to `DIRECT` or `SEGMENTATION` in [`inference/pool.py`](../inference/pool.py).
2. Increase `CACHE_VERSION` in `inference/settings.py`. All measurements are then computed again, because the cache contains only the results of the algorithms and not the predictions of the networks.

The stored ensemble ignores the new columns, and its predictions do not change. A new fit uses them.

After a change of the code, `python run_inference.py` with the test images shows whether the submitted file is still reproduced.

## What is not part of the repository

* **Fits of the constants in the diffusion.** The values of $\alpha$, $\sigma$ and $A$ in [training_targets.md](training_targets.md) were determined in earlier experiments, whose code is not included.
* **Tuning of the mixture.** The fixed weights of the measurement `mixture` ([extraction.md](extraction.md#mixture)) were partially tuned so that it comes close to the best submission known at that time. This was done by Claude, and the code is not available any more. The resulting weights are in [`inference/extract_mixture.py`](../inference/extract_mixture.py).
* **Conversion from Keras to ONNX.** The networks of DL_Track_US were converted to ONNX without other changes ([THIRD_PARTY.md](../THIRD_PARTY.md)). The Kaggle model contains only the converted files, and the script for the conversion is not included.
* **Figures.** The figures in `docs/figures/` are included as pictures, without the scripts that made them.
* **First annotations.** Only the final [reference annotation](../reference_annotations/README.md), to which the ensemble was fitted, is included, but not the first annotations of the test images.

Two parts of the code look duplicated, but are separate on purpose. The [training](../dataset/device_layouts.py) and the [test images](../inference/layouts.py) have different screen layouts, each with its own detector. The random objects in the [test-time augmentation](../inference/tta.py) and in the [training](../training/augmentation.py) draw their random numbers in a different way, and a common function would change the results of one of them.
