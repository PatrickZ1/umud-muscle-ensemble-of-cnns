"""Layout of the training images: region of interest (ROI), scale and device family of every screen layout.

The images are screenshots from different ultrasound devices. Their screens can be told apart by the image size and the grey values
of a few pixels, for example on a scale bar or a logo. We measured the ROI and the scale of each layout once, on its ruler. Three
scales are assumptions: ``512x512`` has no ruler, and ``760x500`` and ``1640x1080`` have rulers without numbers, whose large ticks we
take as 1 cm. All pixels are treated as square.
"""

import numpy as np
from PIL import Image

# Images with a black margin and a ruler on the right: the zoom setting follows from the first bright pixel of the column x = 1150.
# The order matters. (row, layout, ROI left / top / right / bottom, px per cm)
BLACK_WITH_RULER = [
    (222, "1200x800_bl_4.5msk", (210, 88, 987, 695), 542 / 4),
    (230, "1200x800_bl_4.5q", (191, 88, 1008, 728), 143),
    (239, "1200x800_bl_4msk", (164, 90, 1036, 696), 152),
    (248, "1200x800_bl_4q", (140, 101, 1060, 729), 321 / 2),
    (198, "1200x800_bl_5.5msk", (282, 89, 917, 696), 111),
    (216, "1200x800_bl_5q", (231, 87, 968, 728), 257 / 2),
    (209, "1200x800_bl_5msk", (250, 89, 949, 695), 243 / 2),
    (204, "1200x800_bl_5.5q", (264, 87, 935, 728), 468 / 4),
    (189, "1200x800_bl_6msk", (308, 87, 891, 695), 102),
    (194, "1200x800_bl_6q", (293, 88, 907, 728), 214 / 2),
]

# Devices with several layouts form one family. The networks are cross-validated over families, so that every validation fold shows
# devices that the network has not seen. The four folds have similar sizes.
FAMILY_FOLDS = {"purp": 0, "bl": 1, "800x652": 1, "gray5": 2, "1640x1080": 2, "1234x688": 2, "660x556": 2,
                "760x500": 3, "1200x800_compressed": 3, "512x512": 3, "800x600": 3}


def _layout_1200x800(image, red):
    margin = image.getpixel((60, 450))
    if 53 < margin[0] < 61 and 45 < margin[1] < 53 and 53 < margin[2] < 61:  # purple margin
        if red(13, 111) > 240:
            return "1200x800_purp_norm", (238, 62, 960, 797), 720 / 5
        return "1200x800_purp_mirr", (180, 62, 1024, 797), 558 / 5
    if margin[0] < 5:  # black margin
        if red(1185, 117) < 100:
            if red(186, 742) > 100:
                return "1200x800_bl_wide1", (76, 163, 894, 734), 145
            if red(77, 704) > 100:
                return "1200x800_bl_wide2", (77, 94, 941, 695), 303 / 2
            if red(265, 705) > 100:
                return "1200x800_bl_narrow", (263, 93, 756, 696), 174 / 2
            return "1200x800_bl_slant", (82, 94, 1018, 673), 303 / 2
        for row, name, roi, px_per_cm in BLACK_WITH_RULER:
            if red(1150, row) > 80:
                return name, roi, px_per_cm
        return None
    if red(16, 76) > 200:  # grey margin
        return "1200x800_gray_5", (171, 58, 1031, 798), 445 / 3
    if red(1180, 90) > 200:
        if red(1117, 544) > 90:
            return "1200x800_gray_5_mirr_wide", (175, 58, 1024, 796), 441 / 3
        return "1200x800_gray_5_mirr", (230, 58, 970, 797), 441 / 3
    if np.array(image.crop((140, 100, 141, 700))).mean(axis=-1).std() > 5:
        return "1200x800_compressed", (119, 58, 1085, 798), 626 / 4
    return "1200x800_gray_5_clean", (156, 58, 1045, 798), 471 / 3


def _layout_800x600(image, red):
    def is_black(*box):
        return np.array(image.crop(box)).max() < 5

    if image.mode == "L":
        return "800x600_gray", (51, 70, 628, 522), 113
    if red(2, 502) > 185:
        return "800x600_x", (20, 96, 678, 494), 133
    if red(2, 409) > 180:
        if red(51, 528) > 180:
            return "800x600_a", (51, 70, 627, 521), 114
        return "800x600_a_diag", (51, 70, 679, 505), 114
    if red(2, 432) > 180:
        if is_black(100, 74, 101, 510) and is_black(580, 74, 581, 510):
            return "800x600_b_rect", (109, 70, 569, 521), 91
        return "800x600_b_diag", (65, 71, 644, 505), 91
    left_black, right_black = is_black(165, 180, 174, 510), is_black(525, 170, 531, 510)
    return {(True, True): ("800x600_c_narrow", (175, 70, 503, 521), 130 / 2),
            (False, False): ("800x600_c_wide", (147, 70, 532, 521), 151 / 2),
            (False, True): ("800x600_c_left", (106, 70, 532, 516), 151 / 2),
            (True, False): ("800x600_c_right", (147, 70, 590, 507), 152 / 2)}[left_black, right_black]


def _layout(image):
    def red(x, y):
        return image.getpixel((x, y))[0]

    size = image.size
    if size == (1200, 800):
        return _layout_1200x800(image, red)
    if size == (800, 600):
        return _layout_800x600(image, red)
    if size == (800, 652):
        if red(18, 258) > 198:
            return "800x652_ring", (50, 133, 596, 598), 59
        if red(101, 603) > 90:
            return "800x652_wide", (104, 131, 543, 599), 189 / 4
        return "800x652_narrow", (140, 133, 506, 599), 157 / 2
    if size == (1234, 688):
        if red(1215, 80) > 220:
            return "1234x688_mirr", (237, 43, 997, 686), 253 / 2
        return "1234x688", (300, 43, 935, 686), 211 / 2
    return {(512, 512): ("512x512", (0, 0, 512, 512), 80),
            (760, 500): ("760x500", (56, 0, 750, 460), 116),
            (1640, 1080): ("1640x1080", (120, 0, 1620, 998), 253),
            (1074, 688): ("1074x688", (157, 43, 917, 686), 126),
            (660, 556): ("660x556", (99, 43, 563, 553), 77.5)}.get(size)


def find_layout(image: Image.Image):
    """-> layout name, ROI (left, top, right, bottom; px) without its outermost pixels, px per cm."""
    found = _layout(image)
    if found is None:
        raise ValueError(f"unknown screen layout, image size {image.size}")
    name, (left, top, right, bottom), px_per_cm = found
    return name, (left + 1, top + 1, right - 1, bottom - 1), px_per_cm


def device_family(layout):
    if "_purp" in layout:
        return "purp"
    if "_gray_5" in layout:
        return "gray5"
    if "_bl_" in layout:
        return "bl"
    if layout.startswith(("1234x688", "1074x688")):
        return "1234x688"
    for size in ("800x600", "800x652"):
        if layout.startswith(size):
            return size
    return layout
