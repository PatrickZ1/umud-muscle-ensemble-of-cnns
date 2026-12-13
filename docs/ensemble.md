# Ensemble

The networks and algorithms give 184 columns of measurements, of which 128 are used for PA, 175 for FL and 86 for MT. This page describes how they are combined into one prediction. The code is in [`inference/pool.py`](../inference/pool.py) and [`inference/ensemble.py`](../inference/ensemble.py).

## The pool

The measurements form a table, the *pool*. Each of its columns belongs to one combination of a network and an algorithm, and has PA, FL and MT for every image.

| source | columns |
|---|---|
| 15 direct networks × 7 algorithms (`local_basic`, `local_tuned`, `traced_basic`, `traced_whole`, `traced_long_lines`, `traced_long_fit`, `mixture`) | 105 |
| 10 direct networks (without ResNet-50) × 2 algorithms (`arc`, `local_visible_edges`) | 20 |
| 3 direct networks × 3 algorithms (`texture`, `texture_multiscale`, `texture_video`) | 9 |
| 10 segmentation networks × 3 algorithms | 30 |
| public ResNet-34 networks | 7 |
| DL_Track_US | 4 |
| PA calculated from MT and FL | 9 |

The algorithms are explained in [extraction.md](extraction.md). A measurement that failed, or that lies outside the ranges published by the organisers, stays in the table as a gap. It is not replaced by a guess. For each variable, only a part of the columns is used: 128 for PA, 175 for FL and 86 for MT.

## Combining the columns

The simplest combination is the median of all columns. It is robust, but it has two weaknesses. First, all columns count the same, although they are not equally accurate and several of them are nearly copies of each other. Second, errors that are common to most columns remain, for example if nearly all algorithms measure FL too short in the images of one device.

We use a weighted mean for the first problem and a linear correction for the second. For the image $i$ of the device group $g$, with the measurements $x_{im}$ of the columns $m$ and the weights $w_m$:

$$\bar{x}_i = \frac{\sum_m w_m x_{im}}{\sum_m w_m}, \qquad y_i = \mu + s_g\,(\bar{x}_i - \mu) + r_g.$$

Both sums only include the measurements that did not fail. The weights are not negative, so the mean always stays between the smallest and the largest measurement. The constant $\mu$ is the mean of all successful measurements of the pool. The slope $s_g \geq 0$ increases or reduces the distance of the values from $\mu$, and the offset $r_g$ shifts all values of the group. Finally, $y_i$ is limited to the published range.

The weights are the same for all images, and the correction is the same for all images of a device group. The prediction for an image therefore depends only on its measurements and its group.

If all columns with a positive weight fail for an image, $\bar{x}_i$ would be undefined. Every column that is used for the variable therefore has an additional weight of $10^{-6}$. Normally, this has no visible effect, but in such an image, the mean of the remaining measurements is used.

## Fitting the parameters

The weights, slopes and offsets are fitted to reference values of the challenge images. These are the measurements of the reference annotations ([`reference_annotations/README.md`](../reference_annotations/README.md)). The three variables are fitted separately.

The challenge score is a weighted sum of the mean absolute errors of PA, FL and MT. For one variable, we thus minimise the mean absolute difference

$$\frac{1}{n} \sum_i |y_i - R_i|$$

between the prediction and the reference $R_i$. A squared difference would be easier to minimise, but it would give large errors more importance than the score does.

The absolute value has a kink at zero, where standard methods that use derivatives fail. We replace it by its mean under small random shifts, $\mathrm{E}\,|y_i - R_i + \varepsilon|$, where $\varepsilon$ is normally distributed with a standard deviation of 0.15° for PA, 0.6 mm for FL and 0.09 mm for MT. This function is smooth, and for differences much larger than $\varepsilon$, it is practically equal to the absolute value. The values of these standard deviations are not critical and were chosen somewhat arbitrarily based on the typical errors of the measurements.

The minimum is found by a Gauss–Newton method. In each step, the function is approximated by a weighted least-squares problem with bounds, whose solution gives the direction of the next step; the step is shortened if it would increase the error. The fit starts with equal weights and no correction, and takes less than a minute.

Most weights become exactly zero. The columns are strongly correlated, and without the condition $w_m \geq 0$, the best fit would use many negative weights to subtract the errors of one column with those of another which would lead to severe overfitting. With the positivity condition, the weak columns are simply ignored.

## The stored ensemble

[`ensemble/final_b.json`](../ensemble/final_b.json) contains the result of this fit: for each variable the weights of all columns that are not zero, the constant $\mu$ (`centre`), and the slopes and offsets of the groups A to E. These are the numbers behind the submitted file `final_b.csv`, and a normal run only applies them.

We provide these numbers because a new fit does not give exactly the same ones. Near the minimum, different combinations of weights are almost equally good, and the point at which the solver stops depends on the hardware and the number of threads. The measurements also differ slightly from those of the submission, through rounding and through a few failure flags ([reproduction.md](reproduction.md#remaining-differences)). With the stored ensemble, such differences only affect the images concerned. A new fit changes all weights a little, and thus the predictions of all images.

`python run_inference.py --fit-ensemble` repeats the fit with the 309 challenge images and compares both ensembles. With the measurements of a complete run on our computer, the results are:

| | stored ensemble | new fit |
|---|---|---|
| distance to the submitted file, in units of the challenge score | 0.00002 | 0.00013 |
| largest difference of PA, FL, MT in one image | 0.029°, 0.057 mm, 0.013 mm | 0.026°, 0.055 mm, 0.012 mm |
| mean difference of PA, FL, MT | 0.0001°, 0.0003 mm, 0.00004 mm | 0.0012°, 0.0017 mm, 0.0002 mm |

The two ensembles distribute less than 1 % of the total weight differently. Some columns with a small weight occur in only one of them.

## New images

For other images, nothing is fitted either. The stored weights and corrections are applied to their measurements. Images of an unknown device group get the mean slope and the mean offset of the five groups; we could not test how well this works. Some columns combine the frames of a video (`texture_video` and, with its own criterion for similar images, those of the ResNet-34 networks), so the results of an image can change slightly if other frames of the same video are added or removed.
