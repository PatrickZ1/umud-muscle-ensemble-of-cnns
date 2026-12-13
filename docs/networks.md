# Networks and their training

The networks turn the region of interest of an ultrasound image into the quantities from which an algorithm can measure: the edges of the aponeuroses and the direction of the fascicles. The code is in [`inference/networks.py`](../inference/networks.py) and [`training/`](../training/README.md).

## What the networks predict

The most direct approach would train a network to output pennation angle, fascicle length and thickness. The training data do not contain these values, and even if they did, such a network would be hard to check, because a wrong length does not show its cause. We therefore let the networks predict what can be seen in the image, and leave the measurement to explicit algorithms ([extraction.md](extraction.md)).

The *direct networks* predict two things.

* **Fascicle direction:** for every pixel, the doubled angle $2\theta$ of the fascicles and a concentration $\kappa$ that states how certain it is (see [training_targets.md](training_targets.md) for both terms). Together they describe a von Mises distribution ([Mardia & Jupp, 1999](WRITEUP.md#references)). The network has three output channels for this: the first two form a vector with the angle $2\theta$, and the third gives $\kappa$ after a softplus function, which makes it positive.
* **Aponeurosis edges:** for every image column and each aponeurosis, a probability distribution over the 512 rows. Compared with a single predicted row, a distribution can express doubt, for example between two bright bands.

The *segmentation networks* predict three masks: superficial aponeurosis, deep aponeurosis and fascicles. Masks are further away from the measurement than edges and directions, but the errors of these networks differ from those of the direct networks, which is useful in an ensemble.

## Architecture

All networks are U-Nets ([Ronneberger et al., 2015](WRITEUP.md#references)): an encoder reduces the image step by step to coarse, abstract features, and a decoder returns to the full resolution, at each step with the encoder features of the same size. The encoder is pretrained on ImageNet. At full resolution, where the encoder has no features, a small additional block of convolutions is used.

A plain U-Net decides mainly from the neighbourhood of a pixel. In these images, this is sometimes not enough: locally, the deep aponeurosis looks like any other bright band, and only the arrangement of the whole image tells which band it is. Four of the five architectures therefore have two additional parts.

* **Attention on the coarsest features.** Two transformer layers ([Vaswani et al., 2017](WRITEUP.md#references)) connect all positions of the coarsest feature map with each other.
* **Global tokens.** For early, finer feature maps, attention between all pixels would be too expensive. Instead, eight learned queries each collect a summary of the whole map by attention, together with the centre of the positions that they attended to. Every pixel then reads from these eight summaries, again by attention, and takes its own position relative to their centres into account, for example "above the deep aponeurosis".

Both parts are added to the features and start with an output of zero, so the pretrained encoder is not disturbed at the beginning of the training.

In the direct networks with these additions, the last layers of the direction output also receive three maps derived from the predicted edges: for every pixel, the probability that the superficial edge lies above it, the same for the deep edge, and its relative depth between the two.

| name | output | encoder | attention and global tokens |
|---|---|---|---|
| `convnext` | direct | ConvNeXt nano | no |
| `convnext_context` | direct | ConvNeXt nano | yes |
| `resnet50_context` | direct | ResNet-50 | yes |
| `convnext_segmentation` | masks | ConvNeXt nano | yes |
| `resnet34_segmentation` | masks | ResNet-34 | yes |

## Losses

**Direction.** The loss is the negative log-likelihood of the target direction $\theta^*$ under the predicted distribution,

$$-\kappa \cos(2\theta - 2\theta^*) + \log I_0(\kappa) + \text{const},$$

with the modified Bessel function $I_0$. The first term rewards a large $\kappa$ where the direction is right, the second punishes it everywhere, so the loss is smallest if $\kappa$ matches the real error. Where $\kappa$ is small, however, the likelihood hardly corrects the direction. We therefore add $1 - \cos(2\theta - 2\theta^*)$, which does not depend on $\kappa$. Each pixel is weighted with the $\kappa$ of the target, but at least with 3, so that pixels far from all labels still count a little.

**Edges.** The loss is the expected distance between the predicted and the labelled row, in millimetres:

$$\sum_y p(y)\, |y - y^*| \cdot s, \qquad s = \text{mm per pixel}.$$

Millimetres are used because the thickness, which follows from both edges, is scored in millimetres. On its own, this loss favours putting all probability into a single row, even if the network is uncertain. A cross-entropy with a narrow Gaussian around the label (standard deviation 2 px), weighted with 0.1, counteracts this, so that the width of the distribution remains a useful measure of uncertainty.

**Masks.** The loss is the binary cross-entropy for each mask with the pixel weights described in [training_targets.md](training_targets.md). Fascicles cover only a small part of the image, so their pixels count three times. For the aponeuroses, a Dice loss ([Milletari et al., 2016](WRITEUP.md#references)) is added, which measures the overlap of the whole structure.

In all networks, the same loss is also applied to predictions of the earlier decoder stages; their mean is added with a weight of 0.1. Labels that are missing in an image are left out of the mean.

## Changes of the training images

The test images come partly from a device and a muscle that do not occur in the training data. Random changes of the training images make the networks less dependent on the appearance of particular devices ([`training/augmentation.py`](../training/augmentation.py)).

| change | probability |
|---|---|
| left-right flip | 0.5 |
| shrinking along one axis, by up to a factor of 3 | 0.3 |
| rotation by up to 10° | 0.3 |
| either a crop to at least half of each side or added black borders | 0.5 |
| smooth elastic deformation | 0.6 |
| noise (Gaussian, speckle or Poisson) | 0.5 |
| reduction of the resolution, by up to a factor of 4 | 0.5 |
| change of the brightness curve (gamma, sigmoid and similar) | 0.5 |
| reduction of the contrast | 0.5 |
| one to five drawn ellipses, rectangles or lines | 0.5 |
| blur, by up to 5 px | 0.5 |

When the geometry of an image changes, its targets have to follow. A deformation does not only move a fascicle, it also turns it. The directions are therefore transformed with the derivative of the deformation at each pixel, and the aponeurosis edges are determined again in every column of the new image.

## Folds

Each architecture is trained five times: four times with one of four parts of the data held out, and once on all images. A random division into parts would place nearly identical images of the same device in training and validation, and the validation error would tell little about new devices. The parts therefore consist of whole device families. All 25 networks are used for the predictions. Settings, results and instructions for the training are in [`training/README.md`](../training/README.md).
