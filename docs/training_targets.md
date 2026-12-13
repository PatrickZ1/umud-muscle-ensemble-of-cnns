# From sparse labels to training targets

The labels of the training data are masks: some images have a mask of both aponeuroses, others a mask in which a few fascicles are drawn as thin lines. None of the training images has a measured pennation angle, fascicle length or thickness. What can we train from these masks that is useful for the measurements?

The measurements need two things: the position of the inner edge of each aponeurosis, and the direction of the fascicles wherever a fascicle is followed or an angle is taken. This page explains how both are derived from the masks, and how we keep track of how much a derived value can be trusted. The code is in [`dataset/targets.py`](../dataset/targets.py) and [`dataset/orientation_field.py`](../dataset/orientation_field.py).

![A training image with its labels, the derived targets and the confidence](figures/training_targets.png)

*Left: the masks of one training image. Centre: the targets derived from them, i.e. the inner edges of the aponeuroses and a fascicle direction for every pixel. Right: the confidence of the direction, which is high near the labelled fascicles.*

## Edges of the aponeuroses

For each of the 512 columns of the region of interest, the target is one row per aponeurosis: the lower border of the superficial and the upper border of the deep aponeurosis, since these are the edges that face the muscle. From a mask, we take the two uppermost connected parts and read off their borders. The outer 2 % at each end are left out, because the ends of the drawn masks are rounded. Where we drew the edges ourselves as lines, the target is interpolated between the points. Columns without a label have no target and do not contribute to the loss.

## A direction for every pixel

A fascicle mask gives the fascicle direction only along a few lines. The simplest target would use only the pixels on these lines. Then, however, the network would never be told what to predict between the fascicles, although the direction there is hardly in doubt: neighbouring fascicles are nearly parallel. We therefore extend the labelled directions to the whole image, and lower the weight of the target where it is far from a label.

**Directions along the labelled lines.** Each line of the mask is thinned to its centre line. A straight line is fitted to the 31 neighbouring points of every point, which gives a smooth direction $\theta$.

**Why doubled angles.** A fascicle has no start and end, so $\theta$ and $\theta + 180°$ describe the same direction. Averaging angles directly therefore fails: the mean of 1° and 179° is 90°, although both lines are almost horizontal. The vector

$$(u, v) = (\cos 2\theta, \sin 2\theta)$$

is the same for both descriptions and changes smoothly with the direction, so it can be averaged and interpolated. All of our code represents directions in this way.

**Extension by diffusion.** The simplest extension assigns to each pixel the direction of the nearest label. This creates jumps halfway between two fascicles. Anisotropic diffusion ([Perona & Malik, 1990; Weickert, 1998](WRITEUP.md#references)) gives a smooth result instead: we keep $(u, v)$ fixed on the labelled pixels and solve $\nabla \cdot (D\,\nabla u) = 0$ and $\nabla \cdot (D\,\nabla v) = 0$ for all others, where $D$ determines how strongly the values spread. With a constant $D$, every pixel would become an average over the labels in all directions around it. But a fascicle tells us more about the pixels further along its course than about those beside it. The diffusion is therefore stronger along the local direction $t = (\cos\theta, \sin\theta)$ than across it:

$$D = I + \alpha\, t\, t^\top, \qquad \alpha = 7.$$

Here, $I$ is the identity matrix. The value of $\alpha$ gave the smallest error for fascicles that we had left out of the labels, although this error depends only little on it. Since $D$ depends on the directions that we are looking for, the equations are solved repeatedly, each time with the $D$ of the previous solution. The first solution is computed on a grid of 64 × 64 pixels and refined on 256 × 256 and 512 × 512.

**Confidence.** The result is a direction everywhere, also far away from all labels, where it is only a guess. To quantify this, a second quantity $c$ spreads from the labels with the same $D$, but decays on its way:

$$\nabla \cdot (D\,\nabla c) = \lambda\, c, \qquad c = 1 \text{ on the labels}, \qquad \lambda = 5 \cdot 10^{-4}\ \text{(finest grid)}.$$

$c$ has no direct meaning as an error. We convert it to the concentration $\kappa$ of a von Mises distribution ([Mardia & Jupp, 1999](WRITEUP.md#references)), the counterpart of the normal distribution for angles. For large $\kappa$, the doubled angle has a variance of about $1/\kappa$. We assume that this variance has a constant part, which is present even on a label, and a part that grows as $c$ falls:

$$\frac{1}{\kappa} = \sigma^2 + \frac{1 - c}{A\,c}.$$

Both constants were fitted. In 500 masks, we left out one fascicle, computed the field from the others, and chose $\sigma$ and $A$ so that the directions of the left-out fascicles had the highest likelihood. The result, $\sigma = 1/15.65$ and $A = 93.5$, gives the maximum $\kappa = 1/\sigma^2 = 245$ on a label. This corresponds to a standard deviation of 3.7° for $2\theta$, and thus 1.8° for $\theta$.

**Several labels of one image.** If an image has several fascicle masks, a field is computed for each. The vectors $(\cos 2\theta, \sin 2\theta)$ are averaged with the weights $\kappa + 1$; the 1 only matters where all $\kappa$ are close to zero. The new concentration is

$$\kappa = \ell\,\frac{\sum_j \kappa_j^2}{\sum_j \kappa_j},$$

where $\kappa_j$ belongs to the label $j$ and $\ell$ is the length of the averaged vector. This length is 1 if all labels agree and smaller if they do not.

## Masks for the segmentation networks

Besides the networks that predict edges and directions, we train networks that predict the masks themselves. Here, the question is what a missing label means.

**Aponeuroses.** Where we have a mask, it is the target in all columns in which it is labelled, and up to 1 mm beyond its ends. Where we drew only the inner edge, the thickness of the aponeurosis is unknown. The first 0.6 mm beyond the edge, seen from the muscle, are then regarded as aponeurosis and the muscle side as background, while everything further away gets no weight. A strip of 0.3 mm on the muscle side of the edge is left out as well.

**Fascicles.** The target is the centre line of each labelled fascicle with a Gaussian profile of 1 px standard deviation. The annotators labelled only some fascicles, so a pixel without a label may still show one. Every pixel therefore belongs to one of four classes: near a labelled fascicle (full weight); inside the muscle, but without a label (background with a weight of only 0.2); outside the muscle or on an aponeurosis, where there are no fascicles (full weight); and unknown (no weight), which includes the muscle in images without any fascicle label.
