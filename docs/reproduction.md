# Parts that are kept for the reproduction

The main purpose of this repository is to reproduce the submitted file `final_b.csv`. The code therefore repeats everything that influenced it, including a few errors and inconsistencies that we only found later. This page lists them, with the change that would remove each one. We left them in on purpose: the weights of the ensemble were fitted to the resulting measurements, so they only fit to measurements that are made in the same way.

## Errors and inconsistencies

| behaviour | where | how to change it |
|---|---|---|
| Most algorithms decide with square pixels whether a measurement failed, although the measurement itself uses the corrected pixel aspect ([extraction.md](extraction.md#failed-measurements)). | [`inference/measure.py`](../inference/measure.py) | Set `SQUARE_PIXEL_ALGORITHMS = ()`. The corrected measurement then decides itself. |
| In the ResNet-50 networks, PA, FL and MT of `traced_basic` fail together. In the other networks, they fail separately. | `measure_direct` in the same file | Set `JOINT_FAILURE_ARCHITECTURES = ()`. |
| The texture measurements keep values that were found with weaker limits for the edges. In all other algorithms, such values count as failed. | `measure_direct` in the same file | Keep the result of each of the two calls and pass `result.get("failed", True)` to `_result` instead of `False`. |
| The network outputs are rounded to half precision before they are averaged, because they had been stored in this way. | `half_precision` in [`inference/geometry.py`](../inference/geometry.py) | Return `p` unchanged. |
| In the training, the images of an epoch come in the order of the second random draw, because the progress bar had opened the data loader twice. This has no disadvantage, but other orders give other weights. | `order_generator` in [`training/train.py`](../training/train.py) | Return `torch.Generator().manual_seed(seed)`. |

After a change in `inference/`, increase `CACHE_VERSION` in [`inference/settings.py`](../inference/settings.py), so that the stored measurements are not used any more, and start `python run_inference.py --fit-ensemble`. It computes all measurements and fits a new ensemble to them, which belongs to the changed method. To use it in normal runs, replace `ensemble/final_b.json` by `output/refit/final_b.json`. The predictions then differ from the submitted file. We have not tested whether they become more accurate.

## Rounding

Three further details only affect the last digits and need no correction. They are kept because small differences can be amplified: an algorithm may choose the other one of two nearly equal fascicles, and the training may arrive at other weights.

* The mean row of an aponeurosis edge is not divided by the sum of the probabilities again after these were normalised (`_mean_and_sd` in `inference/geometry.py`).
* The smoothed absolute error in the fit of the ensemble is interpolated from a table instead of being calculated exactly (`_error_function` in `inference/ensemble.py`).
* The blur kernel of the image augmentation is normalised twice (`_blur` in `training/augmentation.py`).

## Remaining differences

The predictions do not agree exactly with the submitted file. 38 of the about 118 000 failure flags that enter the ensemble still differ from those of our cached files, most of them because an earlier version decided in another way. About 50 of the measured values also differ by more than 0.02° or 0.02 mm, mostly because of rounding. With the stored ensemble, only the images concerned change: by at most 0.029° in PA, 0.057 mm in FL and 0.013 mm in MT. The distance to the submitted file is 0.00002 in units of the challenge score.

If the ensemble is fitted again, these cases slightly change all weights and therefore the predictions of all images. The distance is then 0.00013, with largest differences of 0.026° in PA, 0.055 mm in FL and 0.012 mm in MT.

The distances come from a complete run on our computer, the numbers of flags and values from stored predictions of our networks. Both give the same distance with the stored ensemble. A run on another computer adds small rounding differences. In addition, the random numbers of some image variants depend on the file names, so the images must have their original names ([README.md](../README.md#differences-to-the-submitted-file)).
