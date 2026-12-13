"""Training losses of both network types, and the validation errors of the direct networks."""

import torch
import torch.nn.functional as F

# direct networks
MIN_KAPPA_WEIGHT = 3.0  # pixels far from all labels still count a little
CROSS_ENTROPY_WEIGHT, CROSS_ENTROPY_SIGMA = 0.1, 2.0  # px
# segmentation networks: weights of the classes 0 to 3 of the fascicle target (dataset/targets.py)
CLASS_WEIGHTS = (0.0, 1.0, 0.2, 1.0)
FASCICLE_WEIGHT = 3.0  # fascicles cover few pixels

AUXILIARY_WEIGHT = 0.1  # loss of the coarser decoder stages


def _mean(values, labelled):
    """Mean over the samples of a batch that have the label."""
    labelled = labelled.float()
    return (values * labelled).sum() / labelled.sum().clamp(min=1.0)


# ------------------------------------------------------------------------------------------------ direct networks
def orientation_loss(predicted, batch):
    """Negative log-likelihood of a von Mises distribution of the doubled angle, plus 1 - cos of the angle error.

    The network predicts a vector: its direction is the doubled fascicle angle, its squared length the concentration kappa."""
    predicted = predicted.float()
    kappa = (predicted ** 2).sum(1)
    unit = predicted * torch.rsqrt(kappa + 1e-4)[:, None]
    error = 1 - (batch["direction"] * unit).sum(1)
    likelihood = kappa * error + torch.log(torch.special.i0e(kappa) + 1e-6)
    weight = batch["kappa"].clamp(min=MIN_KAPPA_WEIGHT) * batch["valid"].float()
    total = weight.sum((1, 2)) + 1e-6
    return (_mean((likelihood * weight).sum((1, 2)) / total, batch["has_fascicles"])
            + _mean((error * weight).sum((1, 2)) / total, batch["has_fascicles"]))


def edge_loss(logits, batch):
    """The network predicts for every image column a distribution of the row of each edge. The loss is the expected distance from the labelled
    edge in mm. On its own, it would favour a distribution concentrated in one row. A small cross-entropy with a Gaussian around
    the label keeps the width of the distribution meaningful."""
    log_p = F.log_softmax(logits.float(), dim=2)
    rows = torch.arange(logits.shape[2], device=logits.device, dtype=torch.float32).view(1, 1, -1, 1)
    difference = rows - batch["edges"][:, :, None]
    distance = (log_p.exp() * difference.abs()).sum(2) * batch["mm_per_px"].view(-1, 1, 1)
    target = torch.exp(-0.5 * (difference / CROSS_ENTROPY_SIGMA) ** 2)
    target = target / target.sum(2, keepdim=True).clamp(min=1e-12)
    cross_entropy = -(target * log_p).sum(2)
    known = batch["edges_known"].float()
    n, labelled = known.sum((1, 2)).clamp(min=1.0), known.flatten(1).any(1)
    return (_mean((distance * known).sum((1, 2)) / n, labelled)
            + CROSS_ENTROPY_WEIGHT * _mean((cross_entropy * known).sum((1, 2)) / n, labelled))


def direct_loss(output, batch):
    return orientation_loss(output["uv"], batch) + edge_loss(output["apo"], batch)


# ------------------------------------------------------------------------------------------------ segmentation networks
def segmentation_loss(output, batch):
    """Weighted binary cross-entropy of all three masks, plus the Dice loss for the aponeuroses."""
    logits, target = output["seg"].float(), batch["masks"]
    cross_entropy = F.binary_cross_entropy_with_logits(logits, target, reduction="none")

    weight = batch["aponeurosis_weight"]
    total = weight.sum((2, 3))
    labelled = total > 0
    p = torch.sigmoid(logits[:, :2])
    overlap, area = (p * target[:, :2] * weight).sum((2, 3)), ((p + target[:, :2]) * weight).sum((2, 3))
    aponeurosis = (cross_entropy[:, :2] * weight).sum((2, 3)) / total.clamp(min=1.0)
    dice = 1 - (2 * overlap + 1) / (area + 1)
    n = labelled.float().sum(1).clamp(min=1)
    aponeurosis, dice = (aponeurosis * labelled).sum(1) / n, (dice * labelled).sum(1) / n

    classes = batch["fascicle_class"]
    weight = torch.tensor(CLASS_WEIGHTS, device=classes.device)[classes.long()] * (1 + (FASCICLE_WEIGHT - 1) * target[:, 2])
    fascicle = (cross_entropy[:, 2] * weight).sum((1, 2)) / weight.sum((1, 2)).clamp(min=1.0)
    known = ((classes == 1) | (classes == 3)).flatten(1).any(1)  # also images without fascicle labels: outside the muscle there are none
    return _mean(aponeurosis, labelled.any(1)) + _mean(dice, labelled.any(1)) + _mean(fascicle, known)


def total_loss(output, batch, task):
    """Loss of the network output, and the same with the added loss of the coarser decoder stages, which exist only in training mode."""
    loss = direct_loss if task == "direct" else segmentation_loss
    main = loss(output, batch)
    if "aux" not in output:
        return main, main
    return main, main + AUXILIARY_WEIGHT * sum(loss(a, batch) for a in output["aux"]) / len(output["aux"])


# ------------------------------------------------------------------------------------------------ validation
def validation_errors(output, batch):
    """Errors of each sample of a direct network, NaN without a label. The orientation errors (deg) are averaged with the weight kappa over the muscle,
    and over the 3 mm next to the deep aponeurosis, where the pennation angle is measured."""
    direction = output["uv"].float()
    unit = direction * torch.rsqrt((direction ** 2).sum(1, keepdim=True) + 1e-8)
    error = torch.rad2deg(0.5 * torch.arccos((unit * batch["direction"]).sum(1).clamp(-1, 1)))
    weight = batch["kappa"] * batch["valid"].float()
    rows = torch.arange(weight.shape[1], device=weight.device, dtype=torch.float32).view(1, -1, 1)
    superficial, deep = batch["edges"][:, :1], batch["edges"][:, 1:]
    both = batch["edges_known"].all(1)
    mm_per_px = batch["mm_per_px"]
    muscle = both[:, None] & (rows > superficial) & (rows < deep)
    near_deep = muscle & (rows > deep - (3.0 / mm_per_px).view(-1, 1, 1))

    def weighted(region):
        w = weight * region.float()
        total = w.sum((1, 2))
        return torch.where(batch["has_fascicles"] & (total > 0), (error * w).sum((1, 2)) / total.clamp(min=1e-6), torch.nan)

    position = (torch.softmax(output["apo"].float(), dim=2) * rows[:, None]).sum(2)
    known, n_both = batch["edges_known"].float(), both.float().sum(1).clamp(min=1)
    edge = ((position - batch["edges"]).abs() * mm_per_px.view(-1, 1, 1) * known).sum((1, 2)) / known.sum((1, 2)).clamp(min=1)
    thickness = [((e[:, 1] - e[:, 0]) * both).sum(1) / n_both for e in (position, batch["edges"])]
    return {"orientation_muscle_deg": weighted(muscle), "orientation_near_deep_deg": weighted(near_deep),
            "edge_mm": torch.where(known.flatten(1).any(1), edge, torch.nan),
            "thickness_mm": torch.where(both.any(1), (thickness[0] - thickness[1]).abs() * mm_per_px, torch.nan)}


def validation_score(errors):
    """Mean of the four errors, divided by the tolerances of the challenge score for angles (6 deg) and thickness (3 mm)."""
    return (errors["orientation_muscle_deg"] / 6 + errors["orientation_near_deep_deg"] / 6 + errors["thickness_mm"] / 3 + errors["edge_mm"] / 3) / 4
