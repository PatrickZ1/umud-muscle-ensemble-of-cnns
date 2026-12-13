# UMUD Challenge: Muscle Architecture in Ultrasound Data

This repository contains the code required to reproduce inference results for the [Kaggle UMUD Challenge](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data). In particular, it contains a single inference script, [run_inference.py](run_inference.py), to reproduce our final submission file `final_b.csv` (the better one of our two final submissions, see [results](docs/WRITEUP.md#results)) based on the trained models. This script includes running all models with TTA (Test Time Augmentation), running various measurement extraction algorithms and applying the fitted ensemble, i.e. a weighted combination of all measurements. The weights of the ensemble are part of the repository; the script can also fit them again to the reference annotations ([origin of these annotations](reference_annotations/README.md)). The same script measures new images. Additionally, this repository also contains the code used to train all our local models. As the complete training takes too long (about 31 hours on two Tesla T4), we have not repeated it with the published code, so its exact reproducibility is not proven. However, we tested the code against the original one on a small part of the data, and both give the same losses and weights in the first epochs. As a further check, the first epoch is repeated on Kaggle with all training data and compared with the original runs. We are therefore confident that it closely reproduces the networks that we used ([details](training/README.md#repeatability)).

The challenge asks for three values in each ultrasound image of a muscle: the pennation angle (PA), the fascicle length (FL) and the muscle thickness (MT). [docs/WRITEUP.md](docs/WRITEUP.md) describes our method.

**Use of AI:** The ideas behind this work mostly come from myself (Patrick Ziegler). The implementation, including some of the decisions on hyperparameters, was primarily done by Claude Code.

## Reproducing the submission

You need Python 3.11 or newer, an NVIDIA GPU with 6 GB of memory, and about 10 GB of disk space. Without a GPU, the script also works after a confirmation, but takes several days.

1. Install the packages:

   ```
   pip install -r requirements.txt
   ```

   On Windows, this installs PyTorch without GPU support; install the [CUDA version](https://pytorch.org/get-started/locally/) of the same PyTorch release first.

2. Download the network weights from [Kaggle](https://www.kaggle.com/models/patrickaiforfun/umud-muscle-ensemble-of-cnns), create the folder `weights/` next to `run_inference.py`, and put all files directly into it.
3. Put the 309 test images of the challenge (`IMG_00001` to `IMG_00309`) directly into `data/images/`. Keep their original file names, since the results depend slightly on them (see [below](#differences-to-the-submitted-file)).
4. Start the script:

   ```
   python run_inference.py
   ```

5. The script checks all inputs within the first minutes and lists everything that is missing. It then shows the assumptions about the images that are explained in the [next section](#screen-layouts-and-other-images), and continues if you type `yes`. [Without a terminal](#running-without-a-terminal), start it with `--yes`; otherwise it stops instead of waiting. This is the only question, apart from the one about a missing GPU at the beginning; afterwards the script runs to the end and writes the results.

The networks and algorithms take a little less than five hours on a laptop with a GTX 1660 Ti and four CPU cores. The measurements are stored after each image, so after an interruption the same command continues where it stopped.

| output | content |
|---|---|
| `output/predictions.csv` | PA, FL and MT of every image, in the format of the challenge; to be compared with [submissions/final_b.csv](submissions/final_b.csv) |
| `output/report.csv` | for every image: the device group, the number of successful measurements of PA, FL and MT (`measurements_*`), the share of the ensemble weight that belongs to them (`usable_weight_*`, 1 if none failed), the source of scale and region (`values_from`), the warnings that you confirmed at the start or with `--yes` (`confirmed_warnings`), and those about the result (`result_warnings`) |
| `output/image_info.csv`, `output/previews/` | scale, region of interest and device group that were used for every image, as a table and as pictures |
| `output/cache/` | stored measurements; can be deleted at the end |

If the file names are those of the 309 test images, the script also prints the distance to the submitted file.

### Running without a terminal

In a Kaggle notebook, on a cluster or with `nohup`, nobody can answer the question of the script. The option `--yes` confirms everything in advance:

```
nohup python -u run_inference.py --yes > run.log 2>&1 &
```

The script still prints all assumptions and warnings, so they are in the log; with `python -u`, they appear there at once. `--yes` also confirms the run without a GPU, which takes several days, so make sure that the log names your GPU. Missing files, unknown screen layouts and other problems that need a correction still stop the script. With images other than the original test images, check `output/image_info.csv` and the pictures in `output/previews/` ([see below](#screen-layouts-and-other-images)) before you use the results.

### Differences to the submitted file

In a complete run on our computer, the distance to the submitted file was 0.00002 in units of the challenge score. The largest differences in single images were 0.03° in PA, 0.06 mm in FL and 0.013 mm in MT. Larger differences can have three reasons:

* **Other file names.** Some of the image variants in the test-time augmentation contain random noise and objects. Their random numbers are derived from the file name, as for the submitted file. If an image is renamed, it gets other random numbers and thus slightly different values. For five test images that we measured under other names, PA changed by up to 0.02°, FL by up to 0.32 mm and MT by less than 0.001 mm; the mean difference was 0.006 in units of the challenge score.
* **Only a part of the images.** Some measurements are combined over the frames of a video. If frames are missing, the values of the others change, in one example by 0.05° in PA and 0.42 mm in FL.
* **Other hardware or software.** Rounding differs between GPUs and library versions. Occasionally, an algorithm then chooses the other one of two nearly equal fascicles.

To come this close, a part of the method is intentionally outdated: the submission was made from cached files of different age, in which the flags of failed measurements came from an older version that treated all pixels as square. The script recomputes the flags with this outdated method. [docs/reproduction.md](docs/reproduction.md) lists this and all other behaviour that we only keep for the reproduction, and how to change it.

### Fitting the ensemble again

The weights and corrections in [ensemble/final_b.json](ensemble/final_b.json) are those behind the submitted file. We provide them because a new fit does not give exactly the same numbers: the result of the solver depends on the hardware and on the number of threads, and the fit reacts to small differences in the measurements. To repeat the fit, put the 309 test images into `data/images/` and start

```
python run_inference.py --fit-ensemble
```

Only here, the images are compared with the originals by their checksums. They may be renamed, but must not be converted or saved again, and the folder must not contain other images. The script first measures all images, which takes as long as a normal run; measurements of an earlier run are used again. It then fits the ensemble to the [reference annotations](reference_annotations/README.md) in less than a minute, and prints the distance to the submitted file for the stored and the new ensemble, and the difference between their weights. In our test, the distance was 0.00002 for the stored and 0.00013 for the new ensemble. The new ensemble and its predictions are written to `output/refit/`; the stored one is not replaced.

## Screen layouts and other images

The measurements depend on the scale, the pixel aspect and the region of interest of every image, and the ensemble on its device group. **The script assumes that the images have exactly the same screen layouts as the original test images of the challenge.** It recognises these layouts by a few pixels, such as ruler marks, and then uses their known values. It cannot notice if another device has a similar screen, or if an image was scaled or cropped in a way that leaves these marks in place. Therefore, please check `output/image_info.csv` and the pictures in `output/previews/` before you type `yes`: the blue lines have to be 1 cm apart, and the red box has to contain only the ultrasound image.

Images have to be 8-bit greyscale or RGB files (png, tif, jpg or bmp) with a single frame and without EXIF rotation. Other files are listed, and the script stops before anything else.

**If a layout is unknown or a value is wrong, you have to provide the correct values.** They belong into the table `data/images/image_info.csv`, which only needs rows for these images. If the script does not recognise the layout of some images, it writes the table with an empty row for each of these images, or `image_info_missing_rows.csv` if you already have a table, and stops. To correct an image with a known layout, copy its row from `output/image_info.csv`. Fill in the values, set `checked` to `yes`, and start the script again:

| column | value |
|---|---|
| `px_per_cm` | number of pixel rows per cm of depth, from the ruler of the image |
| `pixel_aspect` | pixels per cm along x divided by pixels per cm along y; 1 if nothing indicates otherwise |
| `roi_left`, `roi_top`, `roi_right`, `roi_bottom` | rectangle that contains only the ultrasound image (px) |
| `group` | device group `A` to `E` if the screen layout is the same as that of a [group of the challenge](docs/image_geometry.md#pixel-aspect), otherwise `unknown`. Only with an [ensemble fitted to own measurements](docs/extending.md#fitting-the-ensemble-to-own-measurements), other devices also get a letter |
| `checked` | `yes` |

[docs/image_geometry.md](docs/image_geometry.md) explains how to read each value off an image. You can also write the table yourself. For example:

```
image_name,px_per_cm,pixel_aspect,roi_left,roi_top,roi_right,roi_bottom,group,checked
scan_01.png,148.2,0.9073,170,42,1030,798,A,yes
scan_02.png,112.5,1,60,35,820,610,unknown,yes
```

The script shows everything that deserves attention before it computes, and continues only if you type `yes` or started it with `--yes`:

| warning | what to do |
|---|---|
| layouts of the original test images are assumed | Check the previews as described above. |
| unknown device group | The mean correction of the five groups is used. We could not test how accurate this is on other devices. |
| unusual size of the region or unusual pixel aspect | Check `px_per_cm`, `pixel_aspect` and the region. The networks were not tested on images of such a size. |
| the image looks like a known layout, but the table has other values | Check which of them are right. The values of the table are used. |
| identical files | Remove the copies if they are not intended. |
| images treated as frames of one video | Some measurements are combined over such frames. This is intended for the test images of the challenge, which contain parts of videos. If the images do not belong together, measure them one after the other: keep only one of them in the folder, and use another `--output` folder for each run. |

At the end of the run, the results are always written. Two further warnings can follow, which need no answer and are also marked in the column `result_warnings` of `output/report.csv`:

* **Few measurements succeeded.** For these images, measurements with more than half of the ensemble weight failed. Check the images and their values. A value without any successful measurement stays empty. With the original test images, this warning appears for PA in `IMG_00156.tif` to `IMG_00160.tif`; this is expected, and the values agree with the submitted file.
* **Computations ended with an error.** The results were computed without them. Start the script again; it only repeats these computations.

An image takes about one minute. Every run replaces the results of the previous one, unless another folder is given with `--output`. `--images` reads the images from another folder, and `--ensemble` applies another ensemble. [docs/extending.md](docs/extending.md) describes how to evaluate predictions with your own reference measurements, fit the ensemble to them, train with your own labels, and add networks or algorithms.

## Contents

| folder or file | content |
|---|---|
| [run_inference.py](run_inference.py), [inference/](inference) | inference script and its modules |
| [evaluate.py](evaluate.py) | compares predictions with reference measurements |
| [reference_annotations/](reference_annotations/README.md) | the reference annotations, the table of the challenge images, and the description of the viewer |
| [ensemble/](ensemble) | weights and corrections of the ensemble behind the submitted file |
| [view_annotations.py](view_annotations.py) | shows the reference annotations on the images, can change a copy of them, and makes reference measurements of new images ([description](reference_annotations/README.md#viewer-and-editor)) |
| [submissions/](submissions) | the submitted file |
| [dataset/](dataset/README.md) | training data: build script, manual corrections, labelling tool |
| [training/](training/README.md) | training code and Kaggle notebooks for our 25 networks |

| topic | page |
|---|---|
| overview of the method | [docs/WRITEUP.md](docs/WRITEUP.md) |
| from sparse labels to training targets | [docs/training_targets.md](docs/training_targets.md) |
| networks and losses | [docs/networks.md](docs/networks.md) |
| scale, pixel aspect, region of interest, device groups | [docs/image_geometry.md](docs/image_geometry.md) |
| test-time augmentation and pooling | [docs/tta_and_pooling.md](docs/tta_and_pooling.md) |
| measurement algorithms | [docs/extraction.md](docs/extraction.md) |
| ensemble | [docs/ensemble.md](docs/ensemble.md) |
| own data, networks and algorithms | [docs/extending.md](docs/extending.md) |
| errors and inconsistencies that are kept for the reproduction | [docs/reproduction.md](docs/reproduction.md) |

## Licence

Our code is licensed under the [Apache License 2.0](LICENSE); [NOTICE](NOTICE) names the copyright holders. The training data, our network weights, the reference annotations, the weights of the ensemble, the submitted file and the figures are licensed under [CC BY-NC-SA 4.0](LICENSE-DATA), like the images of the challenge from which they were made. The third-party networks and the code adapted from other authors keep their own licences, which are listed in [THIRD_PARTY.md](THIRD_PARTY.md). If you use this repository, please cite it as described in [CITATION.cff](CITATION.cff).
