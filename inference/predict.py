"""Run our networks on an image and pool the 17 test-time variants into one prediction.

Pooling, with the weights w of the variants (0 where a variant does not show the pixel or column):

* orientation: each variant gives a von Mises distribution of the doubled fascicle angle with concentration kappa. The
  weighted mean of the vectors kappa * (cos 2a, sin 2a) is the normalised product of these distributions. Its length, the
  pooled kappa, decreases when the variants disagree.
* aponeurosis rows: weighted mean of the distributions.
* segmentation: weighted mean of the logits, which keeps thin fascicles sharper than a mean of the probabilities.
"""

import numpy as np
import torch

from geometry import Prediction, half_precision
from networks import build_network
from settings import NETWORKS
from tta import variants

SMALLEST_ROW_PROBABILITY = 1e-5


def load_network(name, path, device):
    network = build_network(NETWORKS[name])
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return network.to(device).eval()


def _round_rows(p):
    """Row distributions in half precision, without very small values, normalised again (as stored for the submitted file)."""
    p = np.where(p < SMALLEST_ROW_PROBABILITY, 0, half_precision(p))
    return p / np.maximum(p.sum(1, keepdims=True), 1e-12)


class _WeightedMean:
    """Weighted mean over the variants, computed as a running sum."""

    def __init__(self):
        self.total, self.weight = 0.0, 0.0

    def add(self, x, weight):
        w = 1.0 if weight is None else weight.astype(np.float64)
        self.total = self.total + x.astype(np.float64) * w
        self.weight = self.weight + w

    def value(self):
        return self.total / np.maximum(self.weight, 1e-12)


def row_moments(p):
    """Row distributions (2, H, W) -> mean and variance of the row (2, W)."""
    p = p.astype(np.float64)
    rows = np.arange(p.shape[1])[None, :, None]
    mean = (p * rows).sum(1)
    return mean, (p * (rows - mean[:, None]) ** 2).sum(1)


class Predictor:
    """One network with all test-time variants."""

    def __init__(self, name, path, device):
        self.segmentation = NETWORKS[name]["task"] == "segmentation"
        self.network, self.device, self.variants = load_network(name, path, device), device, variants()

    @torch.no_grad()
    def _run(self, image):
        return self.network(torch.from_numpy(np.ascontiguousarray(image))[None, None].float().to(self.device))

    def __call__(self, image, valid, seed):
        """Image (H, W) in [-1, 1] with mask of valid pixels -> ``Prediction``, or logits (3, H, W) of a segmentation network."""
        return self._predict_masks(image, valid, seed) if self.segmentation else self._predict_direct(image, valid, seed)

    def _predict_masks(self, image, valid, seed):
        mean = _WeightedMean()
        for variant in self.variants:
            p = torch.sigmoid(self._run(variant.forward(image, valid, seed))["seg"][0].float()).cpu().numpy()
            p, weight = variant.inverse_maps(p)
            p = np.clip(half_precision(p).astype(np.float64), 1e-4, 1 - 1e-4)
            mean.add(np.log(p / (1 - p)), weight)
        p = np.clip((1 / (1 + np.exp(-mean.value()))).astype(np.float32).astype(np.float64), 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p)).astype(np.float32)

    def _predict_direct(self, image, valid, seed):
        orientation, rows, first, second = (_WeightedMean() for _ in range(4))
        for variant in self.variants:
            out = self._run(variant.forward(image, valid, seed))
            uv, weight = variant.inverse_orientation(out["uv"][0].float().cpu().numpy())
            uv = uv.astype(np.float64)
            orientation.add(np.sqrt((uv**2).sum(0)) * uv, weight)  # |uv| = sqrt(kappa), so this has the length kappa
            p, weight = variant.inverse_rows(torch.softmax(out["apo"][0].float(), dim=1).cpu().numpy(), valid)
            mean, variance = row_moments(p)
            rows.add(_round_rows(p), weight)
            first.add(mean, weight)
            second.add(variance + mean**2, weight)
        z = orientation.value()
        uv = z / np.sqrt(np.maximum(np.sqrt((z**2).sum(0)), 1e-30))
        mean = first.value()
        sd = np.sqrt(np.maximum(second.value() - mean**2, 0))
        return Prediction(uv.astype(np.float32), rows.value().astype(np.float32), mean, sd)
