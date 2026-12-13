# Measurement algorithms

The networks predict aponeurosis edges and fascicle directions, or masks of both. This page describes how pennation angle (PA), fascicle length (FL) and muscle thickness (MT) are measured from them.

A measurement requires decisions that the predictions do not settle. Which fascicles represent the muscle? How does a fascicle continue outside the image? Where exactly near the deep aponeurosis is the angle taken? The organisers measured three long, clearly visible fascicles per image and extended them linearly, but an algorithm cannot know which three were chosen. Several answers are plausible, and none of them was best for all images. We therefore apply several algorithms to the prediction of every network and leave their combination to the ensemble.

| algorithm | idea | variables used |
|---|---|---|
| `local_basic`, `local_tuned`, `local_visible_edges` | angles in small windows, straight fascicles through many points | PA, FL, MT; `local_visible_edges`: FL |
| `traced_basic`, `traced_whole`, `traced_long_fit` | follow the direction field, then measure each traced fascicle | PA, FL; `traced_whole`: also MT; `traced_long_fit`: FL |
| `traced_long_lines` | mean of three long and certain traced fascicles | FL |
| `mixture` | fixed combination of local, traced and regional measurements | PA, FL |
| `arc` | curved fascicles with a common curvature | FL |
| `texture`, `texture_multiscale`, `texture_video` | direction from the image itself, not from the network | PA, FL |
| `segments`, `segment_field`, `projection` | measurements from the masks of the segmentation networks | PA, FL, MT |
| `resnet34_*`, `dl_track_*` | publicly available networks | PA, FL, MT; single ResNet-34 sets: FL, MT |
| `pa_from_lengths` | PA calculated from MT and FL | PA |

Variables that an algorithm does not measure itself mostly do not take part in the ensemble; the complete list is in [`inference/pool.py`](../inference/pool.py).

The figures on this page show images from the challenge's training data (Ritsche et al., CC BY-NC-SA 4.0), mostly image a0122, and the predictions of networks of fold 1, which did not see these images in their training. The pixel aspect of the image is taken as 1. The same colours are used throughout: light blue for the superficial edge, pink for the deep edge, yellow for fascicles and directions, green for seed points.

## Common steps

All measurements start with the pooled prediction of one network ([tta_and_pooling.md](tta_and_pooling.md)). It is resampled to pixels of equal physical size ([image_geometry.md](image_geometry.md)). Most algorithms ignore the outermost 4 px next to the black padding of the 512 × 512 image, where the predictions are less reliable; only `local_basic` and `traced_basic` use the whole prediction.

**Edges.** In each column of the image, the position of an aponeurosis edge is the mean of its predicted row distribution. A column is used only if the distribution is narrow, i.e. if its standard deviation is below 0.5 mm. If fewer than 40 image columns remain, the limit is raised to 1, 2 and finally 5 mm, and the last limit is used however many columns remain. The local measurement uses the edge itself for MT and PA, and a straight line fitted to its visible part where a line is needed (FL, and MT where the edge is missing). The traced fascicles use the edge as it is and continue it beyond its visible part by a straight line fitted to the last 15, 30 or 60 mm, depending on the algorithm.

**Average direction.** A fascicle has no orientation, so directions are not averaged as angles. Within a region or along a line, they are averaged as doubled-angle vectors $\kappa\,(\cos 2\theta, \sin 2\theta)$ ([training_targets.md](training_targets.md)), i.e. weighted with their certainty $\kappa$. The length of the mean vector divided by the sum of the weights lies between 0 and 1 and tells how well the directions agree; several algorithms use it as a further weight.

![Network output for one image: edges, row distributions, direction field and its certainty](figures/extraction_network_outputs.png)

*Output of one network for the image. a: mean row of the superficial (light blue) and the deep edge (pink) in every column; the white line marks the column of b. b: probability that a pixel row contains the edge in this column, with the mean (dotted line) and the standard deviation (sd, arrow). c: direction field, one yellow segment per pixel of a coarse grid; width and opacity increase with the certainty. d: certainty $\kappa$ of the direction.*

## Local measurement

This algorithm follows the protocol of the organisers as directly as possible.

* **MT** is the vertical distance between the two edges at 10, 50 and 90 % of the width in which both are visible, averaged. At each position, the edge is the mean over ±1 mm in x; where the edge is missing there, the straight line fitted to it is used.
* **PA** is measured in many overlapping windows of 4 mm width along the deep aponeurosis, 1 mm apart. In each window, the average fascicle direction in a thin band 0.5 to 3 mm above the aponeurosis is compared with a straight line fitted to the aponeurosis within 5 mm of the window centre. The band does not touch the aponeurosis, because the predicted directions there tend to follow the aponeurosis itself. A window is skipped if the edge is visible in less than 70 % of that stretch.
* **FL** is measured at seed points that are spread over the width of the muscle: 24 columns from 5 to 95 % of the width in which both edges are visible, each at the relative depths 0.3, 0.5 and 0.7 (0 is the superficial and 1 the deep line). The simplest length would extend the direction at the seed point in both directions. A small local error of the direction would then change the length considerably. Instead, the line is turned to the average direction of all pixels that it crosses. The new line crosses other pixels, so this is repeated four times. The length is the distance between the intersections with the two aponeuroses, for which straight lines are used.

This gives many candidates for PA and FL. Each has a weight, which is high if the directions are certain and agree with each other, and, for FL, if most of the line lies inside the image (the weight is multiplied by the square of the part of the line that lies inside). Their weighted median is the result.

![Local measurement: windows for PA, seed points and lines for FL, and their candidates](figures/extraction_local.png)

*Settings of `local_basic`. a: PA windows (pale yellow, every window), and for four of them the band above the deep edge (dark outline), the mean direction in the band (yellow line) and the line fitted to the deep edge (black dashed); the three white bars mark the positions of MT. b, c: the candidate values of PA and FL; the marker size increases with the weight, which hardly varies for PA in this image, and the dashed line is the weighted median. d: seed points (green), the lines of nine of them after the four iterations (yellow) and the straight lines fitted to the superficial (light blue) and the deep edge (pink), dashed outside the image.*

`local_tuned` takes PA closer to the aponeurosis (0.3 to 2 mm above it), places the seed points deeper (relative depths 0.5, 0.7 and 0.85), reads the direction at a seed point by interpolation instead of from the nearest pixel, and replaces the median by the weighted mean of the middle half of the candidates, those between the weighted quartiles. The median can jump if the candidates form two clusters; this mean cannot. `local_visible_edges` differs from `local_tuned` in two points. First, the FL lines end at the edges as the network predicted them, including their curvature, and not at straight lines fitted to them. Only where an edge is no longer visible, it is continued by a straight line, which is fitted to the last 60 mm of the visible part. Second, the line for the direction of the aponeurosis in PA is fitted over 3 mm instead of 5 mm.

All constants of this measurement extractor were chosen by a Claude agent whilst visually comparing the results of the algorithms on a few test images (this agent never saw any manual labels of the test images).

## Traced fascicles

The local measurement assumes straight fascicles and averages over the whole muscle. Alternatively, we can follow single fascicles. The direction field is smoothed with a Gaussian of 2 px. Starting from a grid of points (relative depths 0.3, 0.5 and 0.7, every 2 mm along the muscle), a path follows the predicted direction in steps of one pixel, upwards and downwards, until it reaches an aponeurosis, leaves the image, or the certainty falls below 15 % of its median in the muscle. Paths that are shorter than 5 mm are dropped.

A path that leaves the image does not have its full length. Continuing it along its own curve would extrapolate small errors of the curvature far beyond the image. As in the protocol of the organisers, the path is replaced by a straight line that is extended to both aponeuroses. The line passes through the lower end of the path. Its direction is the average over the lower half of the path (at least 4 mm) in `traced_basic`, and over the whole path in `traced_whole`; points less than 0.5 mm above the deep aponeurosis are not used, because the field follows the aponeurosis there. Lines that are less than 3° from an aponeurosis at one of their ends, or longer than 300 mm, are dropped. PA is the angle between the path 0.5 to 3 mm above the deep aponeurosis and this aponeurosis, and exists only for paths that reach the deep aponeurosis or end less than 1.5 mm above it.

Neighbouring points often lead to the same fascicle. Lines that meet the deep aponeurosis within the same interval of 2 mm along its course therefore form one fascicle, with the median PA and FL of its lines and the mean of their weights. A weight grows with the certainty and the agreement of the directions along the path and with the part of the line that the path covers. The result is the weighted median over the fascicles, and it exists only if at least three fascicles have a value. In `traced_long_fit`, the edges are extended from a longer part of the aponeurosis (60 mm instead of 30 mm); it differs from `traced_whole` only in the images of device group A ([image_geometry.md](image_geometry.md)). `traced_basic` extends the edges from 15 mm. `traced_long_lines` uses the mean of three lines that are long, certain and at least 3 mm apart, similar to the choice of three long fascicles in the protocol. For these lines, a straight line is fitted to the lower half of each path, and the paths are ranked by their length times their mean certainty.

![Traced fascicles: paths, their straight replacements and the grouping](figures/extraction_traced.png)

*Settings of `traced_basic`. a: seed points (green) and traced paths (yellow, every fourth seed column). b, c: PA and FL of the fascicles that meet the deep aponeurosis in the same interval of 2 mm; the marker size increases with the weight, the colour alternates between neighbouring intervals, and the dashed line is the weighted median. d: paths and straight replacements of every fifth interval (orange and white alternate), the 2 mm intervals on the deep edge (black bars) and the edges extended by straight lines (dashed light blue and pink).*

All constants of this measurement extractor were chosen by a Claude agent whilst visually comparing the results of the algorithms on a few test images (this agent never saw any manual labels of the test images).

## Mixture

`mixture` is a weighted mean of other measurements of the same network with fixed weights ([`inference/extract_mixture.py`](../inference/extract_mixture.py)): the local, one traced and one regional measurement for PA, and two traced and two regional measurements for FL. MT is that of the local measurement. For the regional measurements, the muscle is divided into 5 windows along x, which overlap by half their width, and 4 depth ranges (0.08 to 0.3, 0.3 to 0.5, 0.5 to 0.7 and 0.7 to 0.92 of the distance from the superficial to the deep edge). In each of these regions with at least 400 pixels, the predicted directions are averaged, and the certainty of the average is the agreement of the directions. The field is interpolated linearly in x between the window centres and is constant within a depth range. This removes local errors before the local measurement (with the settings of `local_tuned`) is applied. One of the two regional measurements uses the edges described above. The other determines each edge as the smooth path through the whole image that collects the most probability, so that its neighbours decide about an unclear column. The path is found by dynamic programming: it moves by at most 3 px from one column to the next, steep steps and changes of the distance between the two edges are penalised, and the edges stay at least 2 mm apart.

If a regional measurement is missing, because fewer than 20 columns show both edges or because the local measurement finds no value in the regional field, only its part of the mean is left out: its weight is dropped and the other weights are scaled to sum to 1. This is not counted as a failure of the mixture.

![Regional average of the direction field, and edges as smooth paths](figures/extraction_regional.png)

*a: direction field of the network (yellow, as in the previous figure). b: the 5 × 4 regions (the white bars show the five windows, the dashed lines the depth ranges) and the mean direction of each region (yellow). c: the field that is made from these mean directions and measured locally. d: another training image (a0194), in which the network is unsure about the edges in a part of the columns: the mean row of a column (white circles, every eighth column) exists only where the distribution is narrow, and the smooth paths (light blue and pink) continue the edges through the other columns.*

All constants of this measurement extractor were chosen by a Claude agent whilst visually comparing the results of the algorithms on a few test images (this agent never saw any manual labels of the test images) and comparing the results to the best known ensemble submission at the time of writing.

## Curved fascicles

Real fascicles are often slightly curved, and a curved fascicle is longer than the straight line between its ends. For `arc`, we assume that all fascicles of an image leave the deep aponeurosis at the same angle $\rho$ and have the same curvature $c$. Along such an arc, the angle $\alpha$ to the deep aponeurosis depends only on the height $v$ above it:

$$\cos \alpha(v) = \cos \rho - c\,v.$$

The whole direction field is thus described by two numbers, which are fitted to the prediction by a robust least-squares method. The aponeuroses are the straight lines of the local measurement, and only pixels that are at least 1 mm from them are used. FL is the mean length of 100 such arcs between the aponeuroses, computed as for the reference annotations. The arcs start at regular distances on two thirds of the deep aponeurosis; the third on the side to which the fascicles lean is left out, because these arcs would end far outside the image.

![Curved fascicles: arcs against straight fascicles, and the fitted dependence of the angle on the height](figures/extraction_arc.png)

*a: arcs of the fitted family (yellow) and straight fascicles with the same start and angle (white and black dashed), starting on the deep aponeurosis (green points) and ending at the superficial aponeurosis; both aponeuroses are the straight lines of the local measurement (light blue and pink). b: angle to the deep aponeurosis of the predicted directions at pixels of the muscle (yellow points) and the fitted model (black line; the dashed line is the straight fascicle). The angles are close to 180° because the fascicles lean to the left; PA is 180° − ρ, here about 12°. c: length of the arcs and of the straight fascicles for each starting point. The arcs of this image bend towards the superficial aponeurosis and are therefore shorter than straight fascicles that start at the same angle.*

## Image texture

The algorithms above all take the directions from the network and thus share its errors. The texture measurements therefore take only the edges from the network and the directions from the image. Fascicles appear as bright, nearly parallel lines. A difference of two Gaussian filters emphasises structures of their width. Within the muscle, the result is divided by three times its mean in the neighbourhood (a Gaussian of 2 mm) and limited to the range 0 to 1, which gives a map of the bright lines. In each region of the muscle, we then try all angles between −70° and 70° in steps of 0.5° and average the brightness along parallel lines of this angle. At the right angle, each line runs along a fascicle or between two fascicles, so the averages differ most from each other. The angle with the largest variance is the direction of the region, and the contrast of its variance against the other angles gives the certainty.

These directions go through the local measurement (with the settings of `local_tuned`). `texture` uses one filter and one division into 3 × 3 regions, `texture_multiscale` averages three filters and four divisions and leaves out regions without clear lines, or with lines that are less than 4° from the deep aponeurosis. For consecutive frames of a video, `texture_video` uses the median of `texture` over the frames (PA and FL; the frames are found as described in [`inference/videos.py`](../inference/videos.py)). The texture measurements are computed only with the three direct networks that were trained on all images.

![Image texture: filtered image, regions and directions, and the variance of the line averages as a function of the angle](figures/extraction_texture.png)

*a: the image with the 3 × 3 regions of `texture` (white bars: the three windows; dashed lines: the depth ranges). b: map of the bright lines. c: the direction found in each region (yellow). d: one region of b with parallel lines (yellow) at the angle of the largest variance. e: variance of the line averages in this region as a function of the angle of the lines; the angle of the largest variance is marked in yellow, and the dashed line marks another angle for comparison.*

All constants of this measurement extractor were chosen by a Claude agent whilst visually comparing the results of the algorithms on a few test images (this agent never saw any manual labels of the test images).

## Measurements from masks

The masks of the segmentation networks are converted to edges and directions, so that the same algorithms can be used. The edge lies where the probability of the aponeurosis drops towards the muscle.

* **`segments`:** each connected, elongated part of the fascicle mask (probability above 0.4, inside the muscle, longer than 4 mm, with a width of at most 0.35 of its length) is replaced by a straight line, which is extended to the deep aponeurosis if it ends within 8 mm of it. These lines are measured like traced fascicles.
* **`segment_field`:** the same lines are drawn into a direction field, with a weak general direction of the mask between them, and the field is measured locally.
* **`projection`:** the direction in 3 × 3 regions of the mask is found as for the image texture, and the edges as smooth paths through the image.

![Measurements from masks: masks, segments, direction field and regions](figures/extraction_masks.png)

*Output of the segmentation network of fold 1. a: the masks of the superficial aponeurosis (light blue), the deep aponeurosis (pink) and the fascicles (yellow), and the edges derived from the aponeuroses (solid lines). b: parts of the fascicle mask above the threshold (yellow), and the straight lines that replace them; lines that end at the deep aponeurosis are white, the others orange. c: the direction field of `segment_field`, with the lines of b (yellow) and the weak direction of the mask between them (white). d: the 3 × 3 regions of `projection` on the fascicle mask, the direction in each region (white) and the edges as smooth paths.*

All constants of this measurement extractor were chosen by a Claude agent whilst visually comparing the results of the algorithms on a few test images (this agent never saw any manual labels of the test images).

## Publicly available networks

The rules of the challenge allow publicly available pretrained models. Their errors differ from those of our networks, since they were trained by other people with other methods. Sources and licences are listed in [THIRD_PARTY.md](../THIRD_PARTY.md).

* **ResNet-34 U-Nets** from Kaggle: one pair of networks by watehell and five pairs (folds) by prvsiyan, each with one network for the aponeuroses and one for the fascicles. The measurement is adapted from a public notebook: curves are fitted to the aponeuroses and lines to the fascicles, and PA is taken from a linear fit of the fascicle angles against depth. `resnet34_recipe` follows the complete published procedure with its constants, including a texture measurement; `resnet34_pair` and `resnet34_fold0` to `resnet34_fold4` are the measurements of the single pairs without these constants. As in the original, the PA of near-identical video frames is combined.
* **DL_Track_US:** its aponeurosis network with each of two fascicle networks ([VGG-16 and IFSS-Net](WRITEUP.md#references)). Each is measured in two ways: `lines` is our version of the measurement of DL_Track_US, `geometry` the one of the ResNet-34 networks. These networks mark all aponeuroses in the image, also those of neighbouring muscles. We use the neighbouring pair with the most fascicle probability between them, and treat the image as failed if two pairs are similarly likely.

In both cases, the scale and the pixel aspect come from our image table.

The constants for this extractor were copied and adapted from the original notebooks and code.

## PA from lengths

If fascicles run straight between parallel aponeuroses, then $\sin \text{PA} = \text{MT} / \text{FL}$. For nine of the algorithms, this gives an additional PA column from the medians of their MT and FL over all networks.

## Failed measurements

An algorithm can fail, for example if fewer than three fascicles are found. A failed measurement is left out of the ensemble; it is not replaced by another value. Some algorithms return the value of the local measurement in such a case, or repeat the measurement with weaker limits. These values are either measurements of another algorithm that is already in the pool for the same network, or values found with weaker limits than the algorithm normally uses. They say little about the algorithm that failed, so they count as failed. Only the texture measurements keep the values that they find with weaker limits, as in the submitted file. Values outside the ranges published by the organisers (PA 5 to 45°, FL 30 to 200 mm, MT 10 to 50 mm) count as failed for every algorithm.

### Why most algorithms run twice

For most of our algorithms, the decision whether a measurement has failed is made with a method that we would not choose today. The submitted file unfortunately used a combination of cached files of different age: the measured values came from the corrected geometry, but the flags of the failed measurements from an older run, in which all pixels had been treated as square. Since the fitted ensemble depends on the flags, the submission can only be reproduced if the flags are computed in the same way. The algorithms listed in `SQUARE_PIXEL_ALGORITHMS` in [`inference/measure.py`](../inference/measure.py) therefore run twice, once with the pixel aspect for the values and once with square pixels for the flags. The decision is taken entirely by the second run; the flags of the first run are not used for these algorithms, so a value can enter the pool although the first run had to replace it. The ResNet-50 networks were added later and do not have this problem: all their flags come from the corrected geometry.

This matters only where the pixel aspect of the image is not 1, which is the case for the challenge images of groups A, C and D. For all other images, both runs are the same.

The old flags are not part of this repository. They are computed in every run, for the challenge images and for all other images, with the same code. The weights of the ensemble were fitted to measurements with these flags, so a flag that was computed differently would change which measurements enter the mean of an image. [reproduction.md](reproduction.md) describes how to switch this off.

### Conditions per algorithm

"Square" means that the flags of the algorithm come from the run with square pixels, "corrected" that the single run with the corrected pixel aspect decides. For the ResNet-50 networks, "corrected" applies to every algorithm. An edge is usable if at least 20 columns show it.

| algorithm | counts as failed if | pixels for the decision | PA, FL, MT | replacement values |
|---|---|---|---|---|
| `local_basic`, `local_tuned` | the first attempt does not give all three values, because an edge is not usable, or no window or no seed point gives a candidate. The first attempt uses the edge limit of 0.5 mm, raised to 1, 2 and 5 mm if fewer than 40 columns remain. A repeat with the limits starting at 1, 2 or 5 mm counts as failed | square | together | the values of the repeat are dropped |
| `local_visible_edges` | as above | corrected | together | as above |
| `traced_basic` | for PA, fewer than 3 fascicles (groups of lines that end in the same 2 mm) have a PA; for FL, fewer than 3 have a length; or an edge is not usable | square; ResNet-50 networks: corrected | PA and FL separately; MT never fails by itself. ResNet-50 networks: all three if PA or FL fails | the PA or FL of `local_basic` is dropped. MT is always that of `local_basic` (on the whole prediction), so it fails only without a value |
| `traced_whole`, `traced_long_lines` | for PA or for FL, fewer than 3 fascicles have a value. `traced_long_lines` also fails for FL if no path gives a usable straight line | square | together; `traced_long_lines` also FL alone | the values of `local_tuned` are dropped; MT of `traced_whole` is that of `local_tuned` |
| `traced_long_fit` | as `traced_whole`, with the edges of 60 mm in group A | corrected | together | as above |
| `mixture` | PA: `traced_whole` failed for PA or FL; FL: `traced_whole` failed for PA or FL, or the FL of the traced part with the lower half of the path (`traced_basic` settings, on the masked prediction) failed | square | PA and FL separately; MT never fails by itself | a failed traced part enters the mixture with the value of `local_tuned`, and the mixture is flagged as failed. Missing regional parts are left out of the mean and do not cause a failure |
| `arc` | `local_tuned` failed (it supplies the aponeuroses); or fewer than 400 pixels are used, the fit does not converge, or fewer than 50 of the 100 arcs reach the superficial aponeurosis | corrected | FL only | none |
| `texture`, `texture_multiscale` | the value is missing: an edge is not usable, fewer than 20 columns show both edges, or PA or FL was not found even with the weaker limits | corrected | each value separately | values found with weaker limits are kept |
| `segments` | the masks give no usable edges, or fewer than 3 groups of lines (here 1 mm wide) have a PA or an FL | square | together | the values of the basic local measurement are dropped |
| `segment_field`, `projection` | the masks give no usable edges (for `projection` also: no regions), or the local measurement needs a repeat with weaker limits, as for `local_basic` | square | together | values of the repeat are dropped |
| `resnet34_pair`, `resnet34_fold0` to `resnet34_fold4` | no two aponeuroses are found (bands of 3 % of the image width or more that are at least 6 mm apart and at least 35 % as long as the longest), or no fascicle remains (connected parts between the aponeuroses with at least 6 pixels, a length of at least 4 mm and of three times the width, and an angle of 2 to 60° to the deep aponeurosis) | corrected | together | none. If no fascicle has a length between 10 and 300 mm, FL is set to MT / sin(PA), which does not count as failure |
| `resnet34_recipe` | for each variable, one of the six sets failed (for all variables) or its value is outside the published ranges | corrected | each variable separately | none |
| `dl_track_*_lines` | see the paragraph below | corrected | together | none |
| `dl_track_*_geometry` | see the paragraph below | corrected | together | none |
| `pa_from_lengths/*` | no network has a usable FL or MT for the algorithm | not applicable | PA, from FL and MT | none |

The four DL_Track columns (two fascicle networks, each with `lines` and `geometry`) fail if the pair of aponeuroses is ambiguous. This is the case if the second best pair has at least 0.67 of the fascicle probability of the best, or if a connected part of the aponeurosis mask wider than 0.4 of the image width has its centre between the chosen aponeuroses.

In addition, `lines` fails if

* no neighbouring bands are at least 8 mm apart,
* the deep aponeurosis is steeper than 20° or crosses the superficial one inside the image,
* MT is implausible, i.e. below 5 mm or above 0.9 times the height of the whole image,
* fewer than two fascicles remain. A fascicle is used if its PA lies between 5° and 45° and its FL between 30 and 200 mm. If more than two are left, those are removed whose PA differs from the median by more than three times the median deviation; a median deviation below 1° counts as 1°,
* more than half of the fascicles end further than one image width outside the image,
* the length is noisy, i.e. the standard error of PA changes MT / sin(PA) by more than 25 %.

`geometry` runs the measurement of the ResNet-34 networks on the chosen pair. It fails if this measurement finds no two aponeuroses or fewer than two fascicles, if MT is implausible, or if the length is noisy. If no pair of bands is found, `geometry` looks for the aponeuroses itself.

The published ranges are checked once more in the pool ([`inference/pool.py`](../inference/pool.py)), for every variable of every column: a value counts only if it lies strictly inside the range. For the algorithms that run twice, this is the value of the first run (the stored one). In addition, `measure.py` applies the same limits (including the limits themselves) to the values of the run with square pixels, and a value outside fails the measurement. For the ResNet-50 networks and all other algorithms, only the check in the pool applies.

For the texture measurements, the pool checks the values of `texture_video` after the median over the frames; the frames of a video are found by the similarity of their images, and if no frame of a video has a value, the value is missing. For the ResNet-34 networks, frames of a video are found by a hash of their images; their PA is computed from the fascicles of all frames together, but a frame that failed stays failed.

If all measurements with a fitted weight fail for an image, the ensemble ([ensemble.md](ensemble.md)) uses the mean of its other active measurements, because every active column has a small additional weight. If no active measurement of a variable remains, the result is empty, and `run_inference.py` leaves the cell empty and lists the image in its report.
