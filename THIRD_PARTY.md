# Third-party networks, code and data

We did not create the parts listed here. Each keeps its own licence. The network files are not part of this repository, but of the published [Kaggle model](https://www.kaggle.com/models/patrickaiforfun/umud-muscle-ensemble-of-cnns) with all weights; they are redistributed there so that the submission stays reproducible. The rules of the challenge allow publicly available pretrained models.

## Networks

| files in `weights/` | source and authors | licence | our changes |
|---|---|---|---|
| `resnet34_pair_aponeurosis.pt`, `resnet34_pair_fascicle.pt` | watehell, [umud-r34-unet-weights](https://www.kaggle.com/datasets/watehell/umud-r34-unet-weights) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | file names |
| `resnet34_fold0_*.pt` to `resnet34_fold4_*.pt` | prvsiyan, [umud-r34-5fold-unet-weights](https://www.kaggle.com/datasets/prvsiyan/umud-r34-5fold-unet-weights) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | file names |
| `model-apo-VGG16_*.onnx`, `model-fasc-VGG16_*.onnx`, `model-fasc-IFSS_*.onnx` | Paul Ritsche, Olivier Seynnes, Neil Cronin, [DL_Track_US](https://github.com/PaulRitsche/DL_Track_US) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) (repository) | converted from Keras to ONNX |

The encoders of our own networks started from ImageNet weights of the library [timm](https://github.com/huggingface/pytorch-image-models) by Ross Wightman (Apache-2.0): `convnext_nano.in12k_ft_in1k`, `resnet50.a1_in1k` and `resnet34.a1_in1k`.

## Code

| file | source | licence | our changes |
|---|---|---|---|
| `inference/public_resnet34.py` | public Kaggle notebook ["trying some stuff with ultrasound geometry"](https://www.kaggle.com/code/prvsiyan/trying-some-stuff-with-ultrasound-geometry) by [prvsiyan](https://www.kaggle.com/prvsiyan), which builds on ["UMUD two U-Nets + texture angle"](https://www.kaggle.com/code/mawramusawwar/umud-two-u-nets-texture-angle-lb-0-30652) by Mawra Musawwar. It credits watehell (scale, geometry), Rishabh Bafna (training recipe) and auriclee (depth limits of the PA fit) | Apache-2.0 | scale and pixel aspect from our image table; failed measurements stay empty; additional results without the final factors of the notebook; restructured |
| `inference/dl_track.py` | image preparation and parts of the measurement of [DL_Track_US](https://github.com/PaulRitsche/DL_Track_US), copyright 2023 Paul Ritsche | Apache-2.0 | choice of the muscle, separate pixel sizes in x and y, rejection of unreliable measurements; rewritten |

## Data

The training images and masks and the challenge images belong to the [UMUD challenge](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data) and are licensed under CC BY-NC-SA 4.0. The published training data and the files in `dataset/manual/` are derived from them.

## References

- Ritsche, P., Seynnes, O., & Cronin, N. (2023). DL_Track_US: a python package to analyse muscle ultrasonography images. *Journal of Open Source Software*, 8(85), 5206. https://doi.org/10.21105/joss.05206
- Al Chanti, D., Gonzalez Duque, V., Crouzier, M., Nordez, A., Lacourpaille, L., & Mateus, D. (2021). IFSS-Net: Interactive few-shot Siamese network for faster muscle segmentation and propagation in volumetric ultrasound. *IEEE Transactions on Medical Imaging*, 40(10), 2615–2628. https://doi.org/10.1109/TMI.2021.3058303
