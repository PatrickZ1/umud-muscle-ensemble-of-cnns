# Image geometry: from pixels to millimetres

A network predicts in pixels, the challenge asks for degrees and millimetres. Four properties of each image connect the two. This page explains what they mean, how we obtained them for the challenge images, and how to read them off a new image. They are the columns of the image table, `output/image_info.csv` for all images of a run, and `data/images/image_info.csv` for the values that you provide.

| column | meaning |
|---|---|
| `px_per_cm` | vertical scale: number of pixel rows that correspond to 1 cm of depth |
| `pixel_aspect` | pixels per cm along x divided by pixels per cm along y; 1 for square pixels |
| `roi_left`, `roi_top`, `roi_right`, `roi_bottom` | region of interest: the rectangle with the ultrasound image, without rulers, text and logos (px). Left and top are the first column and row inside, right and bottom the first ones outside |
| `group` | device group `A` to `E`, or `unknown` |

The figure shows the region of interest, the scale and the pixel aspect for one image.

![Region of interest, scale and pixel aspect of one image](figures/image_geometry_roi_scale.png)

*Training image of Ritsche et al. (CC BY-NC-SA 4.0). a: the image file with the region of interest (white rectangle) and a bar of 1 cm, the length of which is `px_per_cm` (drawn for this figure, like all other bars). b: the region, scaled to 512 × 512 px with black padding. The white bars are 1 cm long, and the circle has a diameter of 1 cm; with a pixel aspect of 0.9073, the horizontal bar is shorter than the vertical one, and the circle is narrow. c: after the resampling along x, a centimetre has the same number of pixels in both directions and the circle is round. The pixel aspect of this image is not known; the value of group A is used only for the illustration.*

## Vertical scale

Nearly all ultrasound devices draw a ruler or a scale bar next to the image. `px_per_cm` is the distance of two ruler marks in pixels, divided by their distance in centimetres. It is most precise if the marks are far apart. If, for example, the ruler has its marks for 0 and 5 cm in the rows 42 and 783, then `px_per_cm` = (783 − 42) / 5 = 148.2. MT and FL depend on it directly: an error of 1 % in the scale changes both by 1 %.

Two things need attention. Some rulers have no numbers, and their marks can be 0.5 cm or 1 cm apart; the depth that the device shows as text, or the plausible size of the muscle, helps here. And if an image was resized after it was exported, the scale has to be measured in the resized file.

## Pixel aspect

The organisers stated that the test images are not anisotropically scaled. We found consistently better results when we assumed that some of them are, i.e. that a centimetre has a different number of pixels along x than along y. Such a difference matters for the measurements: if an image is squeezed horizontally, all fascicles appear steeper and shorter than they are. Correcting it improved the public score in all tests that we submitted.

With `pixel_aspect` $= k$, a direction with the slope $\tan\theta$ in the image has the true slope $k\,\tan\theta$, and a horizontal distance of $n$ pixels is $n / (k \cdot \text{px per cm})$ centimetres long. We used one value per device group:

| group | screen layout | $k$ | source |
|---|---|---|---|
| A | 1200 × 800 px, ruler from 0 to 5 cm at the left | 0.9073 | rulers on both axes |
| B | 1088 × 644 px, grey panel at the left | 1 | rulers on both axes |
| C | 1200 × 800 px, ruler at the right | 1.125 | indirect: a public notebook of the challenge, the field of view of the probe, and the matching layout in the training data |
| D | 1200 × 800 px, ruler at the left, image only 3.4 cm wide | 0.847 | the probe marker, which is round but appears about 32 px wide and 38 px high; the value is the mean ratio over all images |
| E | two similar layouts with a horizontal scale bar of 5 cm at the bottom: 512 or 513 rows, and 853 rows | 1 | unknown, square pixels are assumed |

The value for C is the least certain one. The correction is applied to the predictions, not to the images: the networks see the image as it is, as in their training. The predicted maps are then resampled along x to equal pixel sizes, and the directions are corrected accordingly, before any algorithm measures them. The texture measurements, which use the image itself, resample it in the same way. The public networks, DL_Track_US and the measurement of the reference annotations use the same values.

For a new device, the pixel aspect can be determined if the image shows a ruler on both axes, or an object of known shape such as a round marker: divide its width by its height in pixels. If nothing indicates otherwise, 1 is the natural choice.

## Region of interest

The region of interest is the rectangle that contains the ultrasound image. A ruler or text inside it can be mistaken for tissue, while a region that is too small removes a part of the muscle. For images with slanted borders, take the smallest rectangle around the image; the black corners do no harm. The outermost row and column on each side are left out, because they often show the frame of the image. The region is scaled to 512 × 512 px with its proportions kept, and the rest is filled with black.

## Device group

The last step of the ensemble is a linear correction for each device group ([ensemble.md](ensemble.md)). It compensates for systematic differences between our measurements and the reference that depend on the device and the kind of recording. The five groups are those of the table above: each contains the challenge images with the same screen layout, in group E two similar ones.

New images belong to one of the groups only if they have its screen layout. For all others, `unknown` is the right choice. The ensemble then uses the mean of the five corrections. We have not been able to test this on images of an unseen device.

## Detection

We measured these values once per screen layout and checked them for the challenge images. A normal run finds them again: [`inference/layouts.py`](../inference/layouts.py) compares some characteristic pixels, such as ruler marks, with the known layouts. If exactly one of them matches, its values are used. This gives the checked values for all 309 challenge images, but it rests on the assumption that the images have exactly these layouts. Another device can have a similar screen, and the program cannot notice that. It therefore shows the assumption and asks for a confirmation.

Images with another layout, or with values that you want to correct, need a row in `data/images/image_info.csv` ([README.md](../README.md#screen-layouts-and-other-images)). Only the new fit of the ensemble reads the values from the checked table, [`reference_annotations/challenge_images.csv`](../reference_annotations/challenge_images.csv).
