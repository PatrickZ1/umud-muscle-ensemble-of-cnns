"""Recognise the image layouts of the challenge from fixed marks such as rulers and scale bars.

An image with one of these layouts needs no row in the image table (``input_images``). Every ``_layout`` function checks one screen layout
and returns the scale (pixel rows per cm) and the region of interest, or None if the image looks different. The file name is never
used. The pixel aspect cannot be read off most images; it is a fixed value of each layout.
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Layout:
    px_per_cm: float
    pixel_aspect: float
    roi: tuple  # left, top, right, bottom
    group: str


def _centres(mask):
    """Centres of the runs of True in a 1-D mask."""
    change = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return (np.flatnonzero(change == 1) + np.flatnonzero(change == -1) - 1) / 2


def _regular(ticks):
    """At least two ticks, all within 1 px of equal distances."""
    if len(ticks) < 2:
        return False
    k = np.arange(len(ticks))
    return np.abs(ticks - np.polyval(np.polyfit(k, ticks, 1), k)).max() <= 1


def _layout_a(a):
    """1200 x 800 px, six ticks (0 to 5 cm) in the columns 67 to 73."""
    if a.shape != (800, 1200, 3):
        return None
    band = a[:, 67:74].astype(int)
    bright = (band[..., 0] > 115).mean(1) >= 0.5
    ticks = _centres(bright)
    ticks = ticks[ticks < 795]
    if len(ticks) != 6 or np.abs(ticks - (42, 190, 338, 487, 635, 783)).max() > 1 or np.ptp(band[bright], axis=-1).max() > 8:
        return None
    return (783 - 42) / 5, (170, 42, 1030, 798)


def _layout_b(a):
    """1088 x 644 px, bright scale bar in the first column and a grey panel next to it."""
    if a.shape != (644, 1088, 3):
        return None
    bar, panel = a[1:643, 0, 0], np.percentile(a[20:620, 2:130, 0], 90)
    if np.median(bar) < 160 or (bar >= 130).mean() < 0.9 or not 45 <= panel <= 70:
        return None
    return 630.5 / 5, (140, 0, 947, 643)


def _layout_c(a):
    """1200 x 800 px, ticks in column 1150 from row 87 on: two per cm, or five per cm if 15 intervals are visible."""
    if a.shape != (800, 1200, 3) or not (a[87, 1147:1157] == 175).all():
        return None
    ruler = a[:, 1150].mean(-1) > 50
    rows = np.flatnonzero(ruler)
    if rows[0] != 87 or not (rows >= 107).any():
        return None
    first, second, last = 87, rows[rows >= 107][0], rows[-1]
    intervals = round((last - first) / (second - first))
    # left and right border of the ultrasound image for each number of intervals
    borders = {7: (142, 1058), 8: (162, 1038), 9: (210, 990), 10: (249, 951), 11: (281, 919), 12: (307, 893), 13: (330, 870),
               14: (349, 851), 15: (142, 1058)}
    if intervals not in borders or not _regular(_centres(ruler)):
        return None
    left, right = borders[intervals]
    scale = (last - first) / 3 if intervals == 15 else (last - first) / intervals * 2
    grey = a[first + 5 : last - 5].mean(-1)
    outside = np.c_[grey[:, left - 6 : left - 1], grey[:, right + 2 : right + 7]]
    if (not 5.7 < (right - left) / scale < 5.8 or abs(a[1:5, 100:1100].mean() - 26) > 6 or a[5:11, 100:1100].mean() > 3
            or grey[:, left:right].mean() <= 10 or outside.mean() > 10):
        return None
    return scale, (left, 91, right, int(last))


def _layout_d(a):
    """1200 x 800 px, ticks in column 6 from about row 117 on. Longer ticks, visible in column 9, mark 1 cm or 5 cm."""
    if a.shape != (800, 1200, 3):
        return None
    ticks = a[:, 6].mean(-1) > 50
    starts = np.flatnonzero(ticks & ~np.r_[False, ticks[:-1]])
    long_ticks = np.flatnonzero(a[150:, 9].mean(-1) > 50)
    if len(starts) < 2 or abs(starts[0] - 117) > 2 or not len(long_ticks) or not _regular(_centres(ticks)):
        return None
    first, last = int(starts[0]), int(np.flatnonzero(ticks)[-1])
    step = (starts[-1] - first) / (len(starts) - 1)
    scale = 2 * step if 150 + long_ticks[0] - first < 3 * (starts[1] - first) else step
    rows = a[first + 15 : last - 20]
    if not len(rows):
        return None
    empty = (rows.sum(-1) > 15).mean(0) < 0.05  # the image ends at the first empty column on each side of the centre
    left, right = 600 - int(np.argmax(empty[:600][::-1])), 600 + int(np.argmax(empty[600:]))
    if not 2.85 < (right - left) / scale < 2.95:
        return None
    below = a[last + 3 :, left:right]
    image_continues = below.size > 0 and (below.sum(-1) > 15).mean() > 0.5
    return scale, (left, first, right, len(a) if image_continues else last)


def _layout_e_small(a):
    """512 or 513 rows, horizontal scale bar of 5 cm below the image."""
    if a.ndim != 3 or a.shape[0] not in (512, 513) or not 461 <= a.shape[1] <= 466 or not (a[-2, :, 0] == 168).all():
        return None
    if not any(a[-5, start, 0] == a[-5, end, 0] == 168 for start, end in ((49, 438), (52, 441), (53, 442))):
        return None
    return 389 / 5, (0, 0, a.shape[1], a.shape[0] - 10)


def _layout_e_large(a):
    """853 rows, greyscale, horizontal scale bar of 5 cm in the last rows."""
    if a.ndim != 2 or a.shape[0] != 853 or a.shape[1] not in (959, 1069) or not (a[-2] == 170).all():
        return None
    for start, end in ((100, 934), (44, 879)):
        if a[-5, start] == a[-5, end] == 170:
            return (end - start) / 5, (0, 0, a.shape[1], 853)
    return None


# layout, device group, pixel aspect
LAYOUTS = ((_layout_a, "A", 0.9073), (_layout_b, "B", 1.0), (_layout_c, "C", 1.125), (_layout_d, "D", 0.847),
           (_layout_e_small, "E", 1.0), (_layout_e_large, "E", 1.0))


def recognise_layout(path):
    """``Layout`` of the image, or None if it has none or more than one of the known layouts."""
    with Image.open(path) as image:
        a = np.asarray(image)
    found = [Layout(float(match[0]), aspect, match[1], group) for layout, group, aspect in LAYOUTS if (match := layout(a))]
    return found[0] if len(found) == 1 else None
