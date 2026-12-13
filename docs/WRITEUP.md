# Measuring muscle architecture with an ensemble of networks and measurement algorithms

## The task

A skeletal muscle in a longitudinal ultrasound image is bounded by two bright sheets of connective tissue, the superficial aponeurosis at the top and the deep aponeurosis below. Between them run the fascicles, bundles of muscle fibres that appear as thin oblique lines. Three quantities describe this architecture:

* **pennation angle (PA):** the angle between the fascicles and the deep aponeurosis, where the fascicles meet it,
* **fascicle length (FL):** the length of a fascicle between the two aponeuroses; if it leaves the image, fascicle and aponeuroses are extended as straight lines until they meet,
* **muscle thickness (MT):** the vertical distance between the inner edges of the aponeuroses.

The [UMUD challenge](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data) (Ritsche et al., 2026) asks for these three values in 309 images. The organisers measured the images themselves and did not publish their values. A submission is scored by the mean over all images of

$$\frac{1}{3}\left(\frac{|\Delta \text{PA}|}{6°} + \frac{|\Delta \text{FL}|}{12\ \text{mm}} + \frac{|\Delta \text{MT}|}{3\ \text{mm}}\right).$$

The training data have masks of the aponeuroses or of some fascicles, but no measurements. The test images come partly from a device and a muscle that do not occur in the training data.

## Overview

Without measured training images, a network cannot learn the three values directly. We therefore split the task into three steps:

1. **Networks** predict what can be learned from the masks: the edges of the aponeuroses and the direction of the fascicles at every pixel, or masks of both.
2. **Algorithms** measure PA, FL and MT from each prediction. They follow different strategies, since several ways to measure an image are plausible.
3. An **ensemble** combines all measurements by a weighted mean with a linear correction for each device group. It was fitted to reference annotations of the challenge images, which are part of this repository and not the values of the organisers.

```mermaid
flowchart LR
    M[training masks] --> T[edges, direction field, masks]
    T --> N[25 networks]
    I[challenge or new image] --> N
    N -->|17 variants, pooled| A[measurement algorithms]
    P[public networks] --> A
    G[scale, pixel aspect,<br/>region of interest] --> A
    A --> C[pool with 184 columns]
    C --> E[ensemble]
    R[reference annotations] -->|fit| E
    E --> S[PA, FL, MT]
```

The following sections summarise each part. Every part has its own page with the reasons and equations.

## Training data

The training images come from the authors of DL_Track_US (Ritsche et al., 2023), a Python package for the analysis of muscle ultrasound images. They consist of one set with masks of the aponeuroses and one with masks of fascicles, which partly show the same images. Joined, they contain 2470 different images. We corrected 66 masks and drew the aponeurosis edges in the images that had no label of the aponeuroses ([dataset/README.md](../dataset/README.md)).

The fascicle masks show only a few fascicles per image. We turn them into a direction for every pixel: the directions of the labelled fascicles are spread over the image by anisotropic diffusion (Perona & Malik, 1990; Weickert, 1998), which is stronger along the fascicles than across them. The target also states at every pixel how certain the direction is, in the form of the concentration of a von Mises distribution (Mardia & Jupp, 1999). This certainty decreases with the distance to the labels and serves as the weight in the training ([training_targets.md](training_targets.md)).

## Networks

We trained 25 networks: five architectures, each on four cross-validation folds and once on all images. They are U-Nets (Ronneberger et al., 2015) with ConvNeXt (Liu et al., 2022) or ResNet encoders (He et al., 2016), which were pretrained on ImageNet (Deng et al., 2009) and come from the library timm (Wightman, 2019). Three architectures predict the fascicle direction at every pixel and, for each image column, a probability distribution of the row of each aponeurosis edge; two predict masks and are trained with a cross-entropy and a Dice loss (Milletari et al., 2016). The optimiser is AdamW (Loshchilov & Hutter, 2019). Four of the architectures have additional parts based on attention (Vaswani et al., 2017) that connect distant regions of the image, because an aponeurosis can often only be told from other bright bands by the arrangement of the whole image. The folds consist of complete device families, i.e. all screen layouts of a device are in the same fold, so the validation measures how well a network works on unknown devices ([networks.md](networks.md), [training/README.md](../training/README.md)).

Each network sees 17 variants of an image: flipped, shrunk, rotated, with noise, with other contrast. The predictions are moved back to the original image and averaged according to their certainty ([tta_and_pooling.md](tta_and_pooling.md)).

In addition, we use publicly available pretrained networks: ResNet-34 U-Nets that other participants published on Kaggle, and the networks of DL_Track_US, which are based on VGG-16 (Simonyan & Zisserman, 2015) and IFSS-Net (Al Chanti et al., 2021).

## Image geometry

The measurements need the vertical scale and the region of interest of each image. We also correct for a different pixel size along x and y. The organisers stated that the images are not anisotropically scaled, but we found consistently better results (by submitting variants of models with and without anisotropic correction) with the correction ([image_geometry.md](image_geometry.md)).

## Measurement algorithms

The algorithms differ mainly in how they choose and extend the fascicles. Some place straight lines through many points of the muscle, others follow the direction field from point to point or fit a family of curved fascicles to it. Another group takes the direction from the texture of the image and only the edges from the network. MT is measured as the vertical distance of the edges at several positions. Measurements that fail are flagged and not used ([extraction.md](extraction.md)).

For most algorithms, these failure flags are computed with an outdated method, which treats all pixels as square. The submitted file used flags from older cached files that had been made in this way, and it can only be reproduced with the same flags. [reproduction.md](reproduction.md) lists everything that is kept for this reason.

## Ensemble

Each combination of a network and an algorithm gives one column of measurements; with the public networks and the derived columns, there are 184. The prediction is their weighted mean, followed by a linear correction, i.e. a slope and an offset, for each of the five device groups. The weights are not negative and are the same for all images. Weights and corrections were fitted so that the mean absolute difference to the measurements of the [reference annotations](../reference_annotations/README.md) is as small as possible. They are stored in the repository and can be fitted again ([ensemble.md](ensemble.md)). Refer to the documentation of the [reference annotations](../reference_annotations/README.md) for the origin of the measurements and how they were made.

## Results

| submission | public score | private score |
|---|---|---|
| `final_b` | 0.185 | 0.232 |

`final_b` is the better one of our two submissions that were selected for the final ranking. Other submissions, some of which used slightly different pools of measurements, are not part of this repository. Lower scores are better. The public score was computed on a part of the challenge images, the private score on the others.

## References

- Al Chanti, D., Gonzalez Duque, V., Crouzier, M., Nordez, A., Lacourpaille, L., & Mateus, D. (2021). IFSS-Net: Interactive few-shot Siamese network for faster muscle segmentation and propagation in volumetric ultrasound. *IEEE Transactions on Medical Imaging*, 40(10), 2615–2628. https://doi.org/10.1109/TMI.2021.3058303
- Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. *CVPR 2009*, 248–255. https://doi.org/10.1109/CVPR.2009.5206848
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*, 770–778. https://doi.org/10.1109/CVPR.2016.90
- Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. *CVPR 2022*, 11966–11976. https://doi.org/10.1109/CVPR52688.2022.01167
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR 2019*. https://arxiv.org/abs/1711.05101
- Mardia, K. V., & Jupp, P. E. (1999). *Directional statistics*. Wiley. https://doi.org/10.1002/9780470316979
- Milletari, F., Navab, N., & Ahmadi, S.-A. (2016). V-Net: Fully convolutional neural networks for volumetric medical image segmentation. *3DV 2016*, 565–571. https://doi.org/10.1109/3DV.2016.79
- Perona, P., & Malik, J. (1990). Scale-space and edge detection using anisotropic diffusion. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 12(7), 629–639. https://doi.org/10.1109/34.56205
- Ritsche, P., Romney, G., & Faude, O. (2026). *UMUD challenge: Muscle architecture in ultrasound data*. Kaggle. https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data
- Ritsche, P., Seynnes, O., & Cronin, N. (2023). DL_Track_US: a python package to analyse muscle ultrasonography images. *Journal of Open Source Software*, 8(85), 5206. https://doi.org/10.21105/joss.05206
- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI 2015*, 234–241. https://doi.org/10.1007/978-3-319-24574-4_28
- Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *ICLR 2015*. https://arxiv.org/abs/1409.1556
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). Attention is all you need. *NeurIPS 2017*. https://arxiv.org/abs/1706.03762
- Weickert, J. (1998). *Anisotropic diffusion in image processing*. Teubner. https://www.mia.uni-saarland.de/weickert/book.html
- Wightman, R. (2019). *PyTorch image models*. GitHub. https://doi.org/10.5281/zenodo.4414861
