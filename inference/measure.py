"""All measurement algorithms that use our networks, applied to one network and one image.

Every algorithm returns PA (deg), FL (mm) and MT (mm), or NaN for a failed measurement. If an algorithm finds too few fascicles or too
few clear edge positions, it continues with weaker limits or with the local measurement. These values count as failed, except in ``extract_texture``.

Failure with square pixels. The submitted file combined measurements in the corrected geometry with failure flags from an older run
that had treated all pixels as square. Both were read from cached files, and the flags were not updated. The fit of the ensemble
depends on them, so the flags are computed in the same way here: the algorithms in ``SQUARE_PIXEL_ALGORITHMS`` run a second
time without the correction of the pixel aspect, and this second run decides which values failed. The values themselves always
come from the corrected geometry. This only applies to the networks of ``SQUARE_PIXEL_ARCHITECTURES``. The ResNet-50 networks were added
later and have flags from the corrected geometry; for them, the three values of ``traced_basic`` fail together. Networks that are added
to the repository have neither of these two peculiarities.
New images are treated in the same way. docs/reproduction.md lists what is only kept for the reproduction, and how to change it.
"""

import numpy as np

from extract_arc import arc_length
from extract_local import BASIC, TUNED, VISIBLE_EDGES, local_with_retries
from extract_mixture import mixture
from extract_segmentation import projection_measurement, segment_measurements
from extract_texture import texture, texture_multiscale
from extract_traced import HALF_PATH, WHOLE_PATH, WHOLE_PATH_LONG_FIT, complete_with_local, long_lines, traced_measurement
from geometry import confident_edges, erode_valid, mask_prediction, resample_x, to_isotropic, valid_to_isotropic
from settings import LOWER, UPPER

TEXTURE_NETWORKS = ("convnext_full", "convnext_context_full", "resnet50_context_full")
SQUARE_PIXEL_ARCHITECTURES = ("convnext", "convnext_context", "convnext_segmentation", "resnet34_segmentation")
JOINT_FAILURE_ARCHITECTURES = ("resnet50_context",)  # PA, FL and MT of ``traced_basic`` fail together
SQUARE_PIXEL_ALGORITHMS = ("local_basic", "local_tuned", "traced_basic", "traced_whole", "traced_long_lines", "mixture",
                           "segments", "segment_field", "projection")


def _result(values, failed):
    """(values, failed) as arrays for PA, FL, MT. ``values`` is None or has missing entries where nothing was found, ``failed`` is one
    flag for all three or one flag each."""
    values = np.array([(values or {}).get(variable, np.nan) for variable in ("pa", "fl", "mt")], float)
    return values, np.broadcast_to(failed, 3) | ~np.isfinite(values)


def _accepted(results, deciding_results):
    """{algorithm: [PA, FL, MT]} with NaN for every failed value. For the algorithms in ``SQUARE_PIXEL_ALGORITHMS``, a value also fails if
    the deciding run left the value range. The range of the values themselves is checked in ``pool.py``."""
    out = {}
    for name, (values, failed) in results.items():
        if name in SQUARE_PIXEL_ALGORITHMS:
            deciding_values, failed = deciding_results[name]
            with np.errstate(invalid="ignore"):
                failed = failed | (deciding_values < LOWER) | (deciding_values > UPPER)
        out[name] = np.where(failed, np.nan, values).tolist()
    return out


# ---------------------------------------------------------------------------------------------- direct networks
def _direct_results(prediction, full_valid, mm):
    """Results of the algorithms that only need the prediction, and the intermediate results for the others."""
    valid = erode_valid(full_valid)
    masked = mask_prediction(prediction, valid)
    edges = confident_edges(masked, valid, mm)

    # the two basic algorithms use the whole prediction, all others ignore a margin at the padding
    basic = local_with_retries(prediction, full_valid, mm, BASIC)
    traced_basic = traced_measurement(prediction, confident_edges(prediction, full_valid, mm), full_valid, mm, HALF_PATH)
    traced_basic = complete_with_local(traced_basic, basic)
    local = local_with_retries(masked, valid, mm, TUNED)
    half, whole = (complete_with_local(traced_measurement(masked, edges, valid, mm, config), local) for config in (HALF_PATH, WHOLE_PATH))
    whole_failed = whole["pa_failed"] or whole["fl_failed"]
    results = {
        "local_basic": _result(basic, basic["failed"]),
        "local_tuned": _result(local, local["failed"]),
        "traced_basic": _result(traced_basic, (traced_basic["pa_failed"], traced_basic["fl_failed"], False)),
        "traced_whole": _result(whole, whole_failed),
        "traced_long_lines": _result(dict(whole, fl=long_lines(whole, masked, valid, mm)), whole_failed),
        "mixture": _result(mixture(masked, edges, valid, mm, local, half, whole), (whole_failed, whole_failed or half["fl_failed"], False)),
    }
    return results, masked, valid, edges, local, whole


def measure_direct(prediction, image, use_texture, use_arc, square_pixel_flags, joint_failure):
    """Prediction of a direct network on an ``image_info.ImageData`` -> {algorithm: [PA, FL, MT]}."""
    mm = image.mm_per_px
    full_valid = valid_to_isotropic(image.valid, image.pixel_aspect)
    results, masked, valid, edges, local, whole = _direct_results(to_isotropic(prediction, image.pixel_aspect), full_valid, mm)
    deciding = results
    if joint_failure:
        values, failed = results["traced_basic"]
        results["traced_basic"] = values, np.full(3, failed[:2].any())
    if square_pixel_flags and image.pixel_aspect != 1:
        deciding = _direct_results(prediction, image.valid, mm)[0]

    if image.group == "A":  # only here, 60 instead of 30 mm of each aponeurosis edge define its extension
        whole = complete_with_local(traced_measurement(masked, edges, valid, mm, WHOLE_PATH_LONG_FIT), local)
    results["traced_long_fit"] = _result(whole, whole["pa_failed"] or whole["fl_failed"])
    if use_arc:
        columns = np.nonzero(full_valid.any(0))[0]
        fl = np.nan if local["failed"] else arc_length(masked, local["lines"], valid, mm, float(columns.min()), float(columns.max() + 1))
        results["arc"] = _result(dict(fl=fl), False)
        visible = local_with_retries(masked, valid, mm, VISIBLE_EDGES)
        results["local_visible_edges"] = _result(visible, visible["failed"])
    if use_texture:
        pixels = image.network_input if image.pixel_aspect == 1 else resample_x(image.network_input, image.pixel_aspect)
        results["texture"] = _result(texture(pixels, masked, edges, valid, mm), False)
        results["texture_multiscale"] = _result(texture_multiscale(pixels, masked, edges, valid, mm), False)
    return _accepted(results, deciding)


# ---------------------------------------------------------------------------------------------- segmentation networks
def _segmentation_results(logits, full_valid, mm):
    p = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    valid = erode_valid(full_valid)
    segments, segment_field = segment_measurements(p, valid, mm)
    projection = projection_measurement(p, valid, mm)
    return {
        "segments": _result(segments, segments is None or segments["pa_failed"] or segments["fl_failed"]),
        "segment_field": _result(segment_field, segment_field is None or segment_field["failed"]),
        "projection": _result(projection, projection is None or projection["failed"]),
    }


def measure_segmentation(logits, image, square_pixel_flags):
    """Logits (3, H, W) of a segmentation network -> {algorithm: [PA, FL, MT]}."""
    if image.pixel_aspect == 1:
        results = deciding = _segmentation_results(logits, image.valid, image.mm_per_px)
    else:
        corrected = resample_x(logits, image.pixel_aspect), valid_to_isotropic(image.valid, image.pixel_aspect)
        results = _segmentation_results(*corrected, image.mm_per_px)
        deciding = _segmentation_results(logits, image.valid, image.mm_per_px) if square_pixel_flags else results
    return _accepted(results, deciding)
