"""Images of a normal run: the data of every image, the checks, and the preview pictures.

The measurements need the scale, the pixel aspect, the region of interest and the device group of every image (``image_info``).
If an image looks exactly like one of the screen layouts of the original test images, the values of this layout are used, and the user
has to confirm them. For all other images, and to correct values, the user provides a row in ``image_info.csv`` next to the images. Nothing is
repaired automatically: every problem is listed, and the program stops. Images are neither identified by their names nor by checksums.
"""

import math

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from image_info import IMAGE_SUFFIXES, ROI, file_checksum, image_data
from layouts import recognise_layout
from public_resnet34 import video_groups
from settings import GROUPS, ROOT
from videos import find_videos

# in the folder of the images
TABLE, MISSING_ROWS = "image_info.csv", "image_info_missing_rows.csv"
# in the output folder; the first one has the values of all images, in the format of the table
USED_VALUES, PREVIEWS = "image_info.csv", "previews"
REQUIRED = ["image_name", "px_per_cm", "pixel_aspect", *ROI, "group", "checked"]
COLUMNS = ["image_name", "width", "height", *REQUIRED[1:], "note"]  # width, height and note are only information

MIN_REGION_PX = 64
# ranges of the images that were used to train and test the networks
KNOWN_WIDTH_CM, KNOWN_DEPTH_CM, KNOWN_ASPECT = (3.4, 9.3), (2.9, 9.9), (0.84, 1.13)


# ---------------------------------------------------------------------------------------------- files
def shown(path):
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


def list_files(folder):
    """Everything in the folder of the images except the tables and hidden files, so that no file is skipped silently."""
    return sorted(p for p in folder.iterdir() if p.suffix.lower() != ".csv" and not p.name.startswith(".")) if folder.is_dir() else []


def file_problem(path):
    """Reason why a file cannot be used, or None."""
    if path.is_dir():
        return "is a folder; put the images directly into the folder of the images"
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        return "is not a tif, png, jpg or bmp file; convert it or remove it"
    try:
        with Image.open(path) as image:
            image.load()
            size, mode, frames, orientation = image.size, image.mode, getattr(image, "n_frames", 1), image.getexif().get(0x0112, 1)
    except Exception as error:
        return f"cannot be read ({error})"
    if mode not in ("L", "RGB"):
        return f"has the pixel format {mode}; save it as 8-bit greyscale or RGB"
    if frames > 1:
        return f"contains {frames} frames; save every frame as its own file"
    if orientation != 1:
        return "has an EXIF rotation; save it in the orientation in which it is shown"
    other = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if other is None or other.shape != size[::-1]:
        return "cannot be read by OpenCV; save it as png"
    return None


# ---------------------------------------------------------------------------------------------- table
def _write_table(rows, file):
    file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).astype({column: "Int64" for column in ROI}).to_csv(file, index=False)


def _number(text):
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _read_row(row, size):
    """One table row (texts) -> (values, problems)."""
    problems, values = [], {}
    for column in ("px_per_cm", "pixel_aspect", *ROI):
        value = _number(row[column])
        if row[column] == "":
            problems.append(f"{column} is empty")
        elif value is None or (column not in ROI and value <= 0):
            problems.append(f"{column} is not a {'number' if column in ROI else 'positive number'}: {row[column]}")
        elif column in ROI and value != int(value):
            problems.append(f"{column} has to be a whole number: {row[column]}")
        else:
            values[column] = int(value) if column in ROI else value
    if all(column in values for column in ROI):
        left, top, right, bottom = (values[column] for column in ROI)
        if left < 0 or top < 0 or right > size[0] or bottom > size[1]:
            problems.append(f"the region of interest leaves the image ({size[0]} x {size[1]} px)")
        elif right - left < MIN_REGION_PX or bottom - top < MIN_REGION_PX:
            problems.append(f"the region of interest is smaller than {MIN_REGION_PX} px")
    if row["group"] in (*GROUPS, "unknown"):
        values["group"] = row["group"]
    else:
        problems.append(f"group has to be one of {', '.join(GROUPS)} or unknown" + (f": {row['group']}" if row["group"] else ""))
    return values, problems


def _read_table(path):
    """(table of texts, problem or None)"""
    hint = "The values have to be separated by commas, with a point as decimal sign; some spreadsheet programs save them differently."
    try:
        table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig").fillna("").map(str.strip)
    except Exception as error:
        return None, f"{TABLE} cannot be read ({str(error).strip()}). {hint}"
    missing = [column for column in REQUIRED if column not in table.columns]
    if missing:
        return None, f"{TABLE} has no column {', '.join(missing)}. {hint}"
    if table.image_name.duplicated().any():
        return None, f"{TABLE} has several rows for: {', '.join(sorted(set(table.image_name[table.image_name.duplicated()])))}"
    return table, None


def load_images(folder, output):
    """Images of ``folder`` -> (images, names of the images whose values come from a recognised layout, problems). The problems are texts for the user; with
    problems, the list of images is empty."""
    paths = list_files(folder)
    problems = [f"{path.name} {problem}" for path in paths if (problem := file_problem(path))]
    if problems:
        return [], [], problems
    rows = {}
    if (folder / TABLE).exists():
        table, problem = _read_table(folder / TABLE)
        if problem:
            return [], [], [problem]
        rows = {row["image_name"]: row for row in table.to_dict("records")}
        without_file = sorted(set(rows) - {path.name for path in paths})
        if without_file:
            problems.append(f"{TABLE} has rows without an image file: {', '.join(without_file)}")

    images, recognised, unknown, unchecked, used = [], [], [], [], []
    for path in paths:
        with Image.open(path) as image:
            size = image.size
        row = dict(image_name=path.name, width=size[0], height=size[1])
        if path.name in rows:
            values, row_problems = _read_row(rows[path.name], size)
            if rows[path.name]["checked"].lower() != "yes":
                unchecked.append(path.name)
            if row_problems:
                problems.append(f"{path.name}: {'; '.join(row_problems)}")
            note = f"values of {TABLE}"
        elif (layout := recognise_layout(path)) is not None:
            values = dict(px_per_cm=layout.px_per_cm, pixel_aspect=layout.pixel_aspect, group=layout.group, **dict(zip(ROI, map(int, layout.roi))))
            row_problems, note = [], f"values of layout {layout.group}"
            recognised.append(path.name)
        else:
            values, row_problems, note = {}, ["no values"], "layout not recognised: please fill in all values"
            unknown.append(row | dict(note=note))
        _write_preview(path, values, output / PREVIEWS)
        used.append(row | values | dict(note=note))
        if not row_problems:
            images.append(image_data(path, path.name, file_checksum(path), pd.Series(values)))
    _write_table(used, output / USED_VALUES)
    if unknown:
        file = MISSING_ROWS if (folder / TABLE).exists() else TABLE
        _write_table(unknown, folder / file)
        problems.append(f"The screen layout of these images is not known from the original test images: {', '.join(row['image_name'] for row in unknown)}. "
                        "Their scale, pixel aspect, region of interest and device group have to be provided by you. "
                        + (f"{file} was written with one row per image. Fill in the values, and set checked to yes." if file == TABLE else
                           f"{file} was written with their rows. Copy them into {TABLE}, fill in the values, and set checked to yes."))
    if unchecked:
        problems.append(f"checked is not yes in {TABLE} for: {', '.join(unchecked)}")
    if problems:
        return [], [], [*problems, f"README.md explains the columns of {TABLE}. The previews in {shown(output / PREVIEWS)}/ show the present values: the blue "
                        "lines have to be 1 cm apart, and the red box has to contain only the ultrasound image."]
    return images, recognised, []


# ---------------------------------------------------------------------------------------------- warnings
def _outside(value, limits):
    return not limits[0] <= value <= limits[1]


def _image_warnings(image, recognised):
    left, top, right, bottom = image.roi
    width, depth = (right - left) / image.px_per_cm / image.pixel_aspect, (bottom - top) / image.px_per_cm
    warnings = []
    if image.group == "unknown":
        warnings.append("unknown device group: the results are corrected with the mean of the corrections for the groups A to E, which was not "
                        "tested on other devices")
    if _outside(round(width, 1), KNOWN_WIDTH_CM) or _outside(round(depth, 1), KNOWN_DEPTH_CM):
        warnings.append(f"the region of interest is {width:.1f} cm wide and {depth:.1f} cm deep; the training and challenge images "
                        f"are {KNOWN_WIDTH_CM[0]} to {KNOWN_WIDTH_CM[1]} cm wide and {KNOWN_DEPTH_CM[0]} to {KNOWN_DEPTH_CM[1]} cm deep. "
                        "Are px_per_cm and the region correct?")
    if _outside(image.pixel_aspect, KNOWN_ASPECT):
        warnings.append(f"pixel_aspect {image.pixel_aspect:g} is outside the range of the challenge images, {KNOWN_ASPECT[0]} to {KNOWN_ASPECT[1]}")
    layout = None if recognised else recognise_layout(image.path)
    if layout is not None:
        different = [f"{name} {given:g} instead of {expected:g}" for name, given, expected, tolerance in (
                         ("px_per_cm", image.px_per_cm, layout.px_per_cm, 0.002 * layout.px_per_cm),
                         ("pixel_aspect", image.pixel_aspect, layout.pixel_aspect, 0.002),
                         *((name, a, b, 3) for name, a, b in zip(ROI, image.roi, layout.roi))) if abs(given - expected) > tolerance]
        if image.group != layout.group:
            different.append(f"group {image.group} instead of {layout.group}")
        if different:
            warnings.append(f"the image looks like layout {layout.group}, but the table has {', '.join(different)}. The table is used")
    return warnings


def _groups_of(labels, names):
    groups = {}
    for label, name in zip(labels, names):
        groups.setdefault(label, []).append(name)
    return [group for label, group in groups.items() if label != -1 and len(group) > 1]


def image_warnings(images, recognised):
    """[(image names, warning)] for everything that the user has to confirm."""
    names = [image.name for image in images]
    warnings = [([image.name], text) for image in images for text in _image_warnings(image, image.name in recognised)]
    identical = _groups_of([image.checksum for image in images], names)
    warnings += [(group, "identical files. Remove the copies if they are not intended") for group in identical]
    videos = _groups_of(find_videos(images), names)
    videos += [g for g in _groups_of(video_groups([image.path for image in images]), names) if not any(set(g) <= set(v) for v in videos)]
    return warnings + [(group, "treated as frames of one video, over which some measurements are combined. If they do not belong "
                     "together, measure them in separate runs, see README.md")
                       for group in videos if group not in identical]


# ---------------------------------------------------------------------------------------------- previews
def _write_preview(path, values, folder):
    """Image with pixel coordinates at its border and, as far as known, the region of interest and a grid of 1 cm."""
    margin = 45
    with Image.open(path) as image:
        picture = Image.new("RGB", (image.width + margin, image.height + margin), "white")
        picture.paste(image.convert("RGB"), (margin, margin))
        width, height = image.size
    draw, font = ImageDraw.Draw(picture), ImageFont.load_default(13)
    for x in range(0, width, 100):
        draw.line([(margin + x, margin - 8), (margin + x, margin)], "black")
        draw.text((margin + x, margin - 10), str(x), "black", font, "mb")
    for y in range(0, height, 100):
        draw.line([(margin - 8, margin + y), (margin, margin + y)], "black")
        draw.text((margin - 10, margin + y), str(y), "black", font, "rm")
    if all(column in values for column in ROI):
        left, top, right, bottom = (margin + values[column] for column in ROI)
        if left < right and top < bottom:
            if "px_per_cm" in values and "pixel_aspect" in values:
                dy, dx = values["px_per_cm"], values["px_per_cm"] * values["pixel_aspect"]
                if min(dx, dy) >= 5:
                    for x in np.arange(left + dx, right, dx).round().astype(int).tolist():
                        draw.line([(x, top), (x, bottom)], (0, 160, 255))
                    for y in np.arange(top + dy, bottom, dy).round().astype(int).tolist():
                        draw.line([(left, y), (right, y)], (0, 160, 255))
            draw.rectangle([left, top, right, bottom], outline=(255, 60, 60), width=2)
    folder.mkdir(parents=True, exist_ok=True)
    picture.save(folder / f"{path.name}.png")
