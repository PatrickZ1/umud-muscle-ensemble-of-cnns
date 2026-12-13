# Test-time augmentation and pooling

A network gives a slightly different answer if the same image is flipped, rotated by a few degrees or made a little noisier, although the muscle is the same. A part of its error thus depends on such irrelevant details. Test-time augmentation reduces this part: each network sees 17 variants of every image, and its predictions are averaged. The code is in [`inference/tta.py`](../inference/tta.py) and [`inference/predict.py`](../inference/predict.py).

| variants | number |
|---|---|
| original image | 1 |
| left-right flip | 1 |
| image shrunk to 85 % in x, shrunk to 85 % in y, rotated by +4°, rotated by −4° | 4 |
| the same four, flipped | 4 |
| Gaussian noise, speckle noise | 2 |
| gamma 0.8 and 1.25 | 2 |
| reduced contrast | 1 |
| one to three small drawn objects | 2 |

Noise and objects are random. Their random numbers are fixed for each image, so a repeated run draws the same ones: the generator starts from a number derived from the file name, as for the submitted file. A copy of an image under another name therefore gets other noise and objects, and its predictions differ slightly: for five test images, by up to 0.02° in PA, 0.32 mm in FL and less than 0.001 mm in MT.

The figure shows the 17 variants of one image as the network receives them.

![The 17 variants of one training image](figures/tta_variants.png)

*The 17 variants of one training image (Ritsche et al., CC BY-NC-SA 4.0), in the order of the table. The black areas of the shrunk and rotated variants are parts that the transformed image does not show; the prediction has no weight there. The drawn objects are small grey shapes at random places.*

## Moving the predictions back

In a flipped or rotated variant, the prediction belongs to a moved image. Before averaging, it has to be moved back to the original position. For a mask, this is an ordinary interpolation. The other two outputs need more care.

* **Directions** do not only change their place, but also their value: in an image rotated by 4°, all fascicle angles differ by 4°. Each direction vector is multiplied by the matrix of the map, which turns it back.
* **Distributions over the rows** of an image column can be very narrow. Interpolating them directly would blur them and change their total probability. We instead interpolate their cumulative sums and take the differences again, which keeps the probability.

A variant can lack parts of the original image, for example the corners after a rotation. There, its weight in the average is zero. For the edges, this applies to a complete image column if one of its valid pixels is missing, because the edge could lie in the missing part.

## Averaging

What is the right average of 17 predictions of one direction, each with its own certainty? The mean of the angles would ignore the certainty, and it fails for directions anyway (see [training_targets.md](training_targets.md)). Each prediction is a von Mises distribution of the doubled angle $2\theta$ with the concentration $\kappa$. The product of such distributions is again a von Mises distribution, and its vector $\kappa\,(\cos 2\theta, \sin 2\theta)$ is the sum of the vectors of all factors. We use the mean of these vectors over the $n$ variants that show the pixel:

$$\kappa\,(\cos 2\theta, \sin 2\theta) = \frac{1}{n} \sum_{i=1}^{n} \kappa_i\,(\cos 2\theta_i, \sin 2\theta_i).$$

Certain predictions count more, and $\kappa$ decreases if the variants disagree. Dividing by $n$ matters: the sum alone would treat the 17 predictions as independent observations, although they come from the same network and largely share their errors.

The distributions over the rows are averaged as they are. If the variants disagree about an edge, the average becomes wide, which is the intended signal. For the masks of the segmentation networks, the logits (the values before the sigmoid function) are averaged, so that certain predictions count more here as well.

## Why the networks are not averaged

It would be possible to average the predictions of all 25 networks as well and to measure only once. Instead, each network is measured separately, and the ensemble combines the measurements ([ensemble.md](ensemble.md)). In this way, the fit can weight each combination of a network and an algorithm, and a failure of one network does not affect the others.
