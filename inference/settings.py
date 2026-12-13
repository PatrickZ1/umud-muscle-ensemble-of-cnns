"""Folders, constants and network configurations used by all inference modules."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "data" / "images"
REFERENCES = ROOT / "reference_annotations"
REFERENCE = "reference_annotation"  # folder of the annotations to which the ensemble was fitted
ENSEMBLE = ROOT / "ensemble" / "final_b.json"  # fitted weights and corrections behind the submitted file
SUBMISSION = ROOT / "submissions" / "final_b.csv"  # the submitted file, only used for comparisons
WEIGHTS = ROOT / "weights"
OUTPUT = ROOT / "output"
CACHE = OUTPUT / "cache"

WEIGHTS_URL = "https://www.kaggle.com/models/patrickaiforfun/umud-muscle-ensemble-of-cnns"  # our Kaggle model with all weight files, shown if files are missing

# Cached measurements of another version are not used. Increase it after changing code that affects predictions or measurements.
CACHE_VERSION = 1

IMAGE_SIZE = 512  # the region of interest is scaled and padded to this square size (px)
VARIABLES = ("pa_deg", "fl_mm", "mt_mm")
LOWER, UPPER = (5.0, 30.0, 10.0), (45.0, 200.0, 50.0)  # value ranges published with the challenge
SCORE_WEIGHTS = (1 / 18, 1 / 36, 1 / 9)  # the score is the sum of these weights times the mean absolute errors
GROUPS = ("A", "B", "C", "D", "E")  # device groups of the challenge images

# ---------------------------------------------------------------------------------------------- our networks
# context_layers: attention layers on the coarsest features; global_tokens_at: encoder stages followed by a global token branch;
# condition_on_aponeuroses: the fascicle output sees the aponeurosis output; decoder_channels: default = derived from the encoder.
_CONVNEXT, _RESNET50, _RESNET34 = "convnext_nano.in12k_ft_in1k", "resnet50.a1_in1k", "resnet34.a1_in1k"
ARCHITECTURES = {
    "convnext": dict(task="direct", encoder=_CONVNEXT),
    "convnext_context": dict(task="direct", encoder=_CONVNEXT, context_layers=2, global_tokens_at=(0, 1), condition_on_aponeuroses=True),
    "resnet50_context": dict(task="direct", encoder=_RESNET50, context_layers=2, global_tokens_at=(1, 2), condition_on_aponeuroses=True,
                             decoder_channels=(256, 128, 64, 32, 16)),
    "convnext_segmentation": dict(task="segmentation", encoder=_CONVNEXT, context_layers=2, global_tokens_at=(0, 1)),
    "resnet34_segmentation": dict(task="segmentation", encoder=_RESNET34, context_layers=2, global_tokens_at=(1, 2)),
}
FOLDS = ("fold0", "fold1", "fold2", "fold3", "full")  # four cross-validation networks and one trained on all images
NETWORKS = {f"{name}_{fold}": config for name, config in ARCHITECTURES.items() for fold in FOLDS}
DIRECT_NETWORKS = [n for n, c in NETWORKS.items() if c["task"] == "direct"]
SEGMENTATION_NETWORKS = [n for n, c in NETWORKS.items() if c["task"] == "segmentation"]

# ---------------------------------------------------------------------------------------------- third-party networks
RESNET34_SETS = ("pair", "fold0", "fold1", "fold2", "fold3", "fold4")  # one aponeurosis and one fascicle network each
DL_TRACK_APONEUROSIS = "model-apo-VGG16_DiceBCE_512_300"
DL_TRACK_FASCICLE = {"vgg16": "model-fasc-VGG16_DiceBCE_200_512", "ifss": "model-fasc-IFSS_1Encoder_3d_a08_g2_noaug_nocrop_HL"}
