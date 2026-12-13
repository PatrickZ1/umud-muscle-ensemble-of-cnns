"""Measure pennation angle, fascicle length and muscle thickness in ultrasound images of muscles.

    python run_inference.py
    python run_inference.py --fit-ensemble
    python run_inference.py --images FOLDER --output FOLDER

The first command runs all networks and measurement algorithms on the images in ``data/images/``, applies the stored ensemble
``ensemble/final_b.json`` and writes ``output/predictions.csv``. With the original test images of the challenge, this reproduces the submitted
file ``submissions/final_b.csv``. The program assumes that the images have exactly the screen layouts of these test images. For other
images, it asks for a table with their scale and region of interest.

The second command needs the 309 original test images, which are compared by checksum. It fits the ensemble again to the reference
annotations, and reports how close the new and the stored ensemble come to the submitted file. The stored ensemble is not replaced.

With ``--images`` and ``--output``, other folders are used. ``--fit-ensemble --reference FILE`` fits the ensemble to your own measurements of
your own images, and ``--ensemble FILE`` applies the result. docs/extending.md explains this.

Before the computation, the program shows its assumptions and waits for a confirmation. With ``--yes``, it shows them and continues without
asking, for notebooks, clusters and other runs without a terminal.

The measurements are cached in ``output/cache/``. After an interruption, the same command continues where it stopped. See README.md.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "inference"))

import numpy as np
import pandas as pd
import torch

from annotation import measure_reference
from compute import compute_measurements, estimate_hours
from ensemble import (apply_ensemble, compare_ensembles, fit_ensemble, fitted_weight_share, load_ensemble, read_measurements, save_ensemble, score_distance,
                      select_columns, without_measurement)
from image_info import load_challenge_images, read_challenge_table
from input_images import PREVIEWS, TABLE, USED_VALUES, image_warnings, list_files, load_images, shown
from pool import build_pool
from settings import CACHE, ENSEMBLE, IMAGES, OUTPUT, REFERENCE, SUBMISSION, VARIABLES, WEIGHTS, WEIGHTS_URL
from videos import find_videos
from weights import check_weights

# in the output folder
PREDICTIONS, REPORT = "predictions.csv", "report.csv"
REFIT = "refit"  # folder with the results of --fit-ensemble
LOW_WEIGHT_SHARE = 0.5  # images with less usable weight are listed at the end and in the report
OWN_ENSEMBLE, FEW_IMAGES = "ensemble.json", 100  # fit to own measurements: file name, and number of images below which a warning is shown
MAX_LISTED = 10  # entries of long lists that are printed

assume_yes = False  # set by --yes: questions are printed, but not asked


# ---------------------------------------------------------------------------------------------- messages
def heading(text):
    print(f"\n=== {text}")


def warn(*lines):
    """Print a warning and continue."""
    print("\nWARNING")
    for line in lines:
        print(f"  {line}")


def stop(*lines):
    """Print the reasons and end the program."""
    print("\nSTOPPED")
    for line in lines:
        print(f"  {line}")
    sys.exit(1)


def confirm(*lines):
    """Print a warning and continue only if the user types ``yes`` or started the program with --yes. Without both, and without a terminal, the program stops."""
    print("\nPLEASE CONFIRM")
    for line in lines:
        print(f"  {line}")
    if assume_yes:
        print("  Confirmed by --yes.", flush=True)
        return
    if not sys.stdin.isatty():
        stop("This question needs an answer, but the program does not run in an interactive terminal. Start it in a terminal, or add --yes "
             "to confirm everything that is shown above.")
    if input("  Type yes to continue, anything else to stop: ").strip().lower() != "yes":
        stop("Stopped as requested. Measurements that are already computed are kept for the next run.")


# ---------------------------------------------------------------------------------------------- checks before the computation
def prepare_device():
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        return "cuda"
    confirm("No CUDA GPU was found. The networks run on the CPU, which can take several days for 309 images.")
    return "cpu"


def weight_problems():
    """Reasons why the networks cannot be loaded, with instructions."""
    print(f"Checking the network weights in {shown(WEIGHTS)}/ ...")
    missing, wrong = check_weights()
    problems = []
    if missing:
        problems += [f"{len(missing)} weight files are missing in {shown(WEIGHTS)}/: {', '.join(missing)}",
                     f"Download our model with all weight files from {WEIGHTS_URL}, unpack it and put the files directly into this folder."]
    if wrong:
        problems += [f"{len(wrong)} weight files are damaged or were changed: {', '.join(wrong)}",
                     f"Delete them and download them again from {WEIGHTS_URL}."]
    return problems


def error_texts(errors):
    """Warning about computations that ended with an error, or nothing."""
    if not errors:
        return []
    return [f"Computations that ended with an error: {len(errors)}. The results were computed without them. Start the program again to repeat only these computations:",
            *[f"  {image}, {model}: {message}" for image, model, message in errors[:MAX_LISTED]],
            *([f"  ... and {len(errors) - MAX_LISTED} more"] if len(errors) > MAX_LISTED else [])]


# ---------------------------------------------------------------------------------------------- results
def write_prediction(values, images, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(values, columns=VARIABLES)
    table.insert(0, "image_id", [image.name for image in images])
    table.to_csv(path, index=False)


def read_submission():
    return pd.read_csv(SUBMISSION, float_precision="round_trip").set_index("image_id")[list(VARIABLES)]


def print_distance(title, values, images):
    """Distance to the submitted file, without the true values of the organisers."""
    submitted = read_submission().loc[[image.name for image in images]].to_numpy()
    difference = np.abs(values - submitted)
    (pa, fl, mt), (pa_mean, fl_mean, mt_mean) = difference.max(0), difference.mean(0)
    print(f"  {title}: {score_distance(values, submitted):.1e} in units of the challenge score; largest difference {pa:.2g} deg PA, {fl:.2g} mm FL, "
          f"{mt:.2g} mm MT; mean difference {pa_mean:.1g} deg, {fl_mean:.1g} mm, {mt_mean:.1g} mm")


def measure_images(images, device):
    """(pool, errors). The errors are reported together with the results, so a long run never waits for an answer at its end."""
    heading("Measuring the images")
    measured, errors = compute_measurements(images, device)
    return build_pool(measured, find_videos(images)), errors


# ---------------------------------------------------------------------------------------------- normal run
def assumption(recognised, n_images, folder, output):
    """What the program takes for granted about images without a row in the table."""
    return [f"{len(recognised)} of {n_images} images look like the original test images of the challenge. The program assumes that their screen layouts are "
            "exactly the same, and takes scale, pixel aspect, region of interest and device group from the known layouts. If this is wrong for an "
            "image, its results are wrong.",
            f"Check {shown(output / USED_VALUES)} and the pictures in {shown(output / PREVIEWS)}/: the blue lines have to be 1 cm apart, and the red box has to contain "
            f"only the ultrasound image. To correct an image, copy its row to {shown(folder / TABLE)}, change the values, and set checked to yes."]


def warning_texts(warnings):
    """One text per kind of warning, with the images concerned."""
    by_text = {}
    for names, text in warnings:
        by_text.setdefault(text, []).append(", ".join(names))
    return [f"{'; '.join(groups[:MAX_LISTED])}{f' and {len(groups) - MAX_LISTED} more' if len(groups) > MAX_LISTED else ''}: {text}" for text, groups in by_text.items()]


def prepare_images(folder, output, other_problems):
    """Check the images, show all warnings and wait for the confirmation -> (images, recognised names, warnings, device).

    ``other_problems``: function from the images to further problems, which are listed together with the others."""
    if not list_files(folder):
        stop(f"No images were found. Put them into {shown(folder)}/, see README.md.")
    images, recognised, problems = load_images(folder, output)
    problems += weight_problems() + (other_problems(images) if images else [])
    if problems:
        stop(*problems, "Then start the program again.")
    print(f"Images: {len(images)}")
    device = prepare_device()
    print(f"Estimated run time on a GTX 1660 Ti, without cached results: {estimate_hours(images):.1f} h")
    warnings = image_warnings(images, set(recognised))
    texts = (assumption(recognised, len(images), folder, output) if recognised else []) + warning_texts(warnings)
    if texts:
        confirm(*texts)
    return images, recognised, warnings, device


def run_prediction(folder, output, ensemble_file):
    """Measure the images and apply a stored ensemble. Nothing is fitted."""
    heading("Checking the inputs")
    images, recognised, warnings, device = prepare_images(folder, output, lambda images: [])
    ensemble = load_ensemble(ensemble_file)
    pool, errors = measure_images(images, device)
    pool = select_columns(pool, ensemble)
    values, share = apply_ensemble(ensemble, pool, [image.group for image in images]), fitted_weight_share(ensemble, pool)
    unreliable = [[] for _ in images]
    for i, texts in enumerate(unreliable):
        for t, variable in enumerate(VARIABLES):
            if not np.isfinite(values[i, t]):
                texts.append(f"no measurement of {variable} succeeded, the cell stays empty")
            elif share[i, t] < LOW_WEIGHT_SHARE:
                texts.append(f"{variable} is less reliable, the measurements with {1 - share[i, t]:.0%} of the ensemble weight failed")

    heading("Results")
    write_prediction(values, images, output / PREDICTIONS)
    usable = (pool.ok & pool.active).sum(-1)
    report = pd.DataFrame({"image_id": [image.name for image in images], "group": [image.group for image in images]})
    for t, variable in enumerate(VARIABLES):
        report[f"measurements_{variable}"] = [f"{n} of {pool.active[t].sum()}" for n in usable[:, t]]
        report[f"usable_weight_{variable}"] = share[:, t].round(3)
    report["values_from"] = ["known layout" if image.name in recognised else TABLE for image in images]
    report["confirmed_warnings"] = ["; ".join(text for names, text in warnings if image.name in names) for image in images]
    failed = [", ".join(sorted({model for name, model, _ in errors if name == image.name})) for image in images]
    report["result_warnings"] = ["; ".join(texts + ([f"computation ended with an error: {models}"] if models else [])) for texts, models in zip(unreliable, failed)]
    report.to_csv(output / REPORT, index=False)
    print(f"Predictions: {shown(output / PREDICTIONS)}, report: {shown(output / REPORT)}")
    submitted = read_submission()
    if ensemble_file != ENSEMBLE:
        print(f"Ensemble: {shown(ensemble_file)}")
    if {image.name for image in images} == set(submitted.index):
        print_distance(f"Distance to {shown(SUBMISSION)}", values, images)
    elif len(images) == len(submitted):
        print(f"The file names differ from those of the original test images, so there is no comparison with {shown(SUBMISSION)}.")
    print("The random image variants depend on the file names. Copies of the original test images under other names therefore give slightly "
          "different values than the submitted file.")
    listed = [f"  {image.name}: {'; '.join(texts)}" for image, texts in zip(images, unreliable) if texts]
    if listed:
        warn("Few measurements succeeded in these images. Their results were written, and the report marks them:", *listed)
    if errors:
        warn(*error_texts(errors))


# ---------------------------------------------------------------------------------------------- new fit
def run_fit(folder, output):
    """Fit the ensemble again and compare it with the stored one. Both are applied to the same measurements."""
    heading("Checking the inputs for a new fit of the ensemble")
    images, problems = load_challenge_images(folder)
    if problems:
        problems = [f"The fit needs the original files of all test images of the challenge in {shown(folder)}/, and no other images. They are "
                    "compared by their checksums and may be renamed, but not converted or saved again.", *problems]
    problems += weight_problems()
    if problems:
        stop(*problems, "Then start the program again.")
    print(f"All {len(images)} images are original test images. Scale, region of interest and device group come from the table of these images"
          + (f"; {shown(folder / TABLE)} is not used." if (folder / TABLE).exists() else "."))
    device = prepare_device()
    print(f"Estimated run time on a GTX 1660 Ti, without cached results: {estimate_hours(images):.1f} h")
    pool, errors = measure_images(images, device)
    groups = [image.group for image in images]

    heading("Fitting the ensemble to the reference annotations")
    stored, fitted = load_ensemble(ENSEMBLE), fit_ensemble(measure_reference(REFERENCE, read_challenge_table()), pool, groups)
    refit = output / REFIT
    save_ensemble(fitted, refit / ENSEMBLE.name)
    values = apply_ensemble(fitted, pool, groups)
    write_prediction(values, images, refit / PREDICTIONS)
    print(f"Distance to the submitted file {shown(SUBMISSION)}:")
    print_distance("stored ensemble", apply_ensemble(stored, select_columns(pool, stored), groups), images)
    print_distance("new ensemble", values, images)
    print("Difference between the two ensembles:" if stored["columns"] == fitted["columns"] else "The new ensemble has other columns than the stored one.")
    for variable, (moved, n_stored, n_fitted, common) in compare_ensembles(stored, fitted).items() if stored["columns"] == fitted["columns"] else ():
        print(f"  {variable}: {moved:.2%} of the weight is distributed differently; {n_stored} columns have a weight in the stored and {n_fitted} in the new ensemble, {common} in both")
    print(f"New ensemble and its predictions: {shown(refit)}/. To use it in normal runs, replace {shown(ENSEMBLE)} by {shown(refit / ENSEMBLE.name)}, or start them with --ensemble {shown(refit / ENSEMBLE.name)}.")
    if errors:
        warn(*error_texts(errors))


def run_own_fit(folder, output, reference_file):
    """Fit an ensemble to the user's own measurements of the images."""
    heading("Checking the inputs for a fit of the ensemble to your own measurements")
    try:
        reference = read_measurements(reference_file)
    except (OSError, ValueError) as error:
        stop(f"{shown(reference_file)} cannot be used: {error}")

    def problems_of(images):
        names = [image.name for image in images]
        without = [name for name in names if name not in reference.index or not np.isfinite(reference.loc[name]).all()]
        unknown = [image.name for image in images if image.group == "unknown"]
        return ([f"{shown(reference_file)} needs PA, FL and MT of every image. Missing: {', '.join(without)}"] if without else []) + (
               [f"The fit needs a group for every image, see docs/extending.md. The group is unknown for: {', '.join(unknown)}"] if unknown else [])

    images, _, _, device = prepare_images(folder, output, problems_of)
    if len(images) < FEW_IMAGES:
        warn(f"Only {len(images)} images: the fit has up to 175 weights per variable, and adapts to the errors of so few measurements.")
    pool, errors = measure_images(images, device)
    groups, measured = [image.group for image in images], reference.loc[[image.name for image in images]].to_numpy()

    heading("Fitting the ensemble to your measurements")
    left_out = without_measurement(pool)
    unusable = [variable for t, variable in enumerate(VARIABLES) if left_out[:, t].all()]
    if unusable:
        stop(f"No measurement succeeded in any image for {', '.join(unusable)}.")
    if left_out.any():
        warn("No measurement succeeded in these images. They are left out of the fit of the variable:",
             *[f"  {variable}: {', '.join(image.name for image, out in zip(images, left_out[:, t]) if out)}" for t, variable in enumerate(VARIABLES) if left_out[:, t].any()])
    stored, fitted = load_ensemble(ENSEMBLE), fit_ensemble(measured, pool, groups)
    refit, values = output / REFIT, apply_ensemble(fitted, pool, groups)
    save_ensemble(fitted, refit / OWN_ENSEMBLE)
    write_prediction(values, images, refit / PREDICTIONS)
    for title, result in (("stored ensemble", apply_ensemble(stored, select_columns(pool, stored), groups)), ("new ensemble", values)):
        usable = np.isfinite(result).all(1)
        print(f"  Distance of the {title} to your measurements: {score_distance(result[usable], measured[usable]):.3f} in units of the challenge score")
    print("The new ensemble was fitted to these images, so its distance does not show how accurate it is for others. Compare its predictions for images "
          "that were not used in the fit with evaluate.py.")
    print(f"To use it: python run_inference.py --ensemble {shown(refit / OWN_ENSEMBLE)}, with the same group for the same device.")
    if errors:
        warn(*error_texts(errors))


# ---------------------------------------------------------------------------------------------- main program
def main():
    global assume_yes
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fit-ensemble", action="store_true", help="fit the ensemble again to the reference annotations and compare it with the stored one; "
                                                                    "needs the 309 original test images of the challenge")
    parser.add_argument("--reference", type=Path, metavar="FILE", help="with --fit-ensemble: fit to these measurements of your own images instead; a table with "
                                                                       "the columns of the predictions")
    parser.add_argument("--images", type=Path, default=IMAGES, metavar="FOLDER", help=f"folder of the images, default {shown(IMAGES)}")
    parser.add_argument("--output", type=Path, default=OUTPUT, metavar="FOLDER", help=f"folder of the results, default {shown(OUTPUT)}; the cache stays in {shown(CACHE)}")
    parser.add_argument("--ensemble", type=Path, default=ENSEMBLE, metavar="FILE", help=f"ensemble to apply, default {shown(ENSEMBLE)}")
    parser.add_argument("--yes", action="store_true", help="confirm all warnings in advance, for runs without a terminal; they are still printed")
    arguments = parser.parse_args()
    assume_yes = arguments.yes
    folder, output, ensemble = (path.resolve() for path in (arguments.images, arguments.output, arguments.ensemble))
    if folder == output:
        parser.error("--images and --output have to be different folders")
    if arguments.reference and not arguments.fit_ensemble:
        parser.error("--reference needs --fit-ensemble; to compare predictions with a reference, use evaluate.py")
    if arguments.fit_ensemble and ensemble != ENSEMBLE:
        parser.error("--ensemble cannot be combined with --fit-ensemble")
    if not ensemble.is_file():
        parser.error(f"{ensemble} does not exist")
    if arguments.reference:
        run_own_fit(folder, output, arguments.reference.resolve())
    elif arguments.fit_ensemble:
        run_fit(folder, output)
    else:
        run_prediction(folder, output, ensemble)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Start the program again to continue; everything that is already computed is kept.")
        sys.exit(130)
