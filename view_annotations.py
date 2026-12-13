"""Show the reference annotations on the challenge images, with their measurements, or annotate images.

    python view_annotations.py
    python view_annotations.py --edit my_annotations
    python view_annotations.py --edit my_annotations --empty
    python view_annotations.py --edit my_annotations --images my_images

The first command only shows the annotations. The second one also changes them: it starts from the published annotations and saves every
change to ``reference_annotations/my_annotations/``. The published annotations are never overwritten, and ``run_inference.py`` only uses
these. The images must be in ``data/images/`` under their original names. On Linux, tkinter may need its own system package.

With ``--empty``, the editor starts without any annotation. With ``--images``, it annotates the images of another folder, also without any
annotation at the start. Their scale and region of interest come from the known screen layouts or from the table ``image_info.csv`` in this
folder, as for ``run_inference.py``. The editor also writes PA, FL and MT of all annotated images to ``measurements.csv``, which can be used
with ``evaluate.py`` and ``run_inference.py --fit-ensemble --reference``. reference_annotations/README.md describes the controls.
"""

import argparse
import os
import sys
import tkinter as tk
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent / "inference"))
from annotation import STATE, arc_points, fascicles, measure
from settings import IMAGES, OUTPUT, REFERENCE, REFERENCES, VARIABLES

N_DRAWN = 9  # number of fascicles drawn
GRAB_RADIUS = 14  # screen px
MIN_ZOOM, MAX_ZOOM = 0.1, 10.0
MIN_LINE = 0.1  # shortest line that is accepted as a new aponeurosis, as a share of the width of the region of interest
# standard deviations of the random changes in a copy of the previous annotation: ends of the aponeuroses (mm), pennation angle (deg), curvature (1/mm)
COPY_NOISE_MM, COPY_NOISE_DEG, COPY_NOISE_PER_MM = 0.05, 0.1, 2e-5
PARTS = {"sup": "the lower edge of the superficial aponeurosis", "deep": "the upper edge of the deep aponeurosis", "fascicles": "one fascicle"}
VIEW_HELP = "left / right: other image   mouse wheel, + or -: zoom   drag: move the image"
EDIT_HELP = ("left / right: other image (changes are saved)   mouse wheel, + or -: zoom   drag: move an aponeurosis, one of its ends, or the image\n"
             "drag a fascicle: pennation angle (Shift: curvature)   0: straight fascicles   F: other side   C: copy the previous image")
DRAW_HELP = "left / right: other image (changes are saved)   mouse wheel, + or -: zoom   middle mouse button: move the image   C: copy the previous image"


def load_states(folder):
    return pd.read_csv(folder / "annotation_state.csv", float_precision="round_trip").set_index("image_name")[list(STATE)]


def empty_states(names):
    """Annotations without any values. Images that are not annotated yet have empty cells in the file."""
    return pd.DataFrame(np.nan, index=pd.Index(names, name="image_name"), columns=list(STATE))


def save_table(table, file, **options):
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_suffix(".tmp")
    table.to_csv(temporary, **options)
    os.replace(temporary, file)


def missing_part(state):
    """The part of an annotation that has to be drawn next (a key of ``PARTS``), or None if the annotation is complete."""
    return next((part for part, name in zip(PARTS, ("sup_y_left", "deep_y_left", "pennation_deg")) if not np.isfinite(state[name])), None)


def drawn_values(state, image, height, part, start, end):
    """State values of a part that is drawn as a line between two points (px), or nothing if the line is too short."""
    if part == "fascicles":
        upper, lower = sorted((start, end), key=lambda point: point[1])
        straight = {"fascicle_curvature_per_mm": 0.0}
        values = fascicle_through(state | straight, image, lower, *upper, bend=False)
        return values | straight if values else {}
    (x0, y0), (x1, y1) = sorted((start, end))
    if x1 - x0 < MIN_LINE * (image.roi_right - image.roi_left):
        return {}
    return {f"{part}_y_{side}": float(np.clip(y0 + (y1 - y0) / (x1 - x0) * (border - x0), 0, height - 1))  # the line stays inside the image
            for side, border in (("left", image.roi_left), ("right", image.roi_right))}


def same_geometry(a, b):
    return all(getattr(a, name) == getattr(b, name) for name in ("px_per_cm", "pixel_aspect", "roi_left", "roi_top", "roi_right", "roi_bottom"))


def copied_state(state, image, height, random):
    """A copy of an annotation with very small random changes, as a start for the next frame of a video. Straight fascicles stay straight."""
    copy = {name: float(np.clip(state[name] + random.normal(0, COPY_NOISE_MM * image.px_per_cm / 10), 0, height - 1)) for name in STATE[:4]}
    copy["pennation_deg"] = float(np.clip(state["pennation_deg"] + random.normal(0, COPY_NOISE_DEG), -89, 89))
    curvature = state["fascicle_curvature_per_mm"]
    return copy | {"fascicle_curvature_per_mm": float(curvature + random.normal(0, COPY_NOISE_PER_MM)) if curvature else 0.0}


def fascicle_lines(state, image):
    """Drawn fascicles {number: points in px of the image}. Fascicles that do not reach the superficial aponeurosis are left out."""
    left, right = image.roi_left / image.pixel_aspect, image.roi_right / image.pixel_aspect
    x0 = left + np.linspace(0.08, 0.92, N_DRAWN) * (right - left)
    y0, direction, curvature, length = fascicles(state, left, right, image.px_per_cm, x0)
    lines = {}
    for i in np.flatnonzero(np.isfinite(length)):
        x, y = arc_points(x0[i], y0[i], direction[i], curvature, np.linspace(0, length[i], 40))
        lines[i] = np.column_stack([x * image.pixel_aspect, y])
    return lines


def hit_fascicle(state, image, x, y, radius):
    """Fascicle under the mouse: its start on the deep aponeurosis and the distance from the mouse to its nearest point, or None."""
    best = None
    for line in fascicle_lines(state, image).values():
        start, end = line[:-1], line[1:]
        step = end - start
        position = np.clip(((np.array([x, y]) - start) * step).sum(1) / np.maximum((step ** 2).sum(1), 1e-12), 0, 1)
        points = start + position[:, None] * step
        distance = np.hypot(*(points - [x, y]).T)
        i = np.argmin(distance)
        if distance[i] <= radius:
            radius, best = distance[i], (line[0], points[i] - [x, y])
    return best


def fascicle_through(state, image, start, x, y, bend):
    """State values with which the fascicle from ``start`` passes through (x, y): the pennation angle, or the curvature if ``bend``."""
    dx, dy = (x - start[0]) / image.pixel_aspect, y - start[1]
    chord = np.hypot(dx, dy)
    if dy >= 0 or chord < 0.1 * image.px_per_cm:  # below the aponeurosis or too close to the start
        return {}
    tilt = np.arctan((state["deep_y_right"] - state["deep_y_left"]) * image.pixel_aspect / (image.roi_right - image.roi_left))
    chord_direction, mm = np.arctan2(dy, dx), image.px_per_cm / 10.0
    if bend:
        direction = tilt + np.radians(state["pennation_deg"])
        direction += np.pi if np.sin(direction) > 0 else 0.0
        half_turn = (chord_direction - direction + np.pi) % (2 * np.pi) - np.pi
        return {"fascicle_curvature_per_mm": float(2 * np.sin(np.clip(half_turn, -np.pi / 3, np.pi / 3)) / chord * mm)}
    half_turn = np.arcsin(np.clip(0.5 * state["fascicle_curvature_per_mm"] / mm * chord, -1, 1))
    angle = (np.degrees(chord_direction - half_turn - tilt) + 90) % 180 - 90
    return {"pennation_deg": float(np.clip(angle, -89, 89))}


def hit(state, image, x, y, radius):
    """What lies under the mouse: the names of the state values to move (one end or both ends of an aponeurosis), or None."""
    ends = [(np.hypot(x - border, y - state[f"{name}_y_{side}"]), [f"{name}_y_{side}"])
            for name in ("sup", "deep") for side, border in (("left", image.roi_left), ("right", image.roi_right))]
    position = (np.clip(x, image.roi_left, image.roi_right) - image.roi_left) / (image.roi_right - image.roi_left)
    lines = [(abs(y - (1 - position) * state[f"{name}_y_left"] - position * state[f"{name}_y_right"]), [f"{name}_y_left", f"{name}_y_right"])
             for name in ("sup", "deep") if image.roi_left - radius <= x <= image.roi_right + radius]
    for candidates in (ends, lines):  # the ends have priority
        distance, names = min(candidates, default=(np.inf, None))
        if distance <= radius:
            return names
    return None


class Viewer:
    def __init__(self, root, images, states, output=None, folder=IMAGES):
        """``output``: folder for changed annotations, None = only show them. ``folder``: folder of the images."""
        self.root, self.images, self.states, self.output = root, list(images.itertuples()), states, output
        self.index, self.zoom, self.offset = 0, 1.0, (0.0, 0.0)
        self.dragged, self.fascicle, self.changed, self.pending_redraw = None, None, False, None
        self.folder, self.drawn, self.pan_start = folder, None, (0.0, 0.0)  # drawn: part of a new annotation and the start of its line
        root.title("Reference annotations")
        root.geometry("1400x900")
        if output is not None:
            self.random = np.random.default_rng()
            self.measurements = {image.image_name: self.measure(image, states.loc[image.image_name]) for image in self.images}
            if (output / "annotation_state.csv").exists():  # the scale or the region of an image may have been corrected since the last time
                self.save_measurements()
            bar = tk.Frame(root)
            bar.pack(fill=tk.X)
            tk.Button(bar, text="Copy previous image (C)", command=self.copy_previous, takefocus=False).pack(side=tk.LEFT, padx=3, pady=4)
            self.status = tk.StringVar()
            tk.Label(bar, textvariable=self.status, anchor="w").pack(side=tk.LEFT, padx=12)
        self.canvas = tk.Canvas(root, bg="#181818", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda event: self.redraw())
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", lambda event: self.release())
        self.canvas.bind("<ButtonPress-2>", self.start_pan)
        self.canvas.bind("<B2-Motion>", self.pan)
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.bind(event, self.wheel)
        root.bind("<Left>", lambda event: self.show(self.index - 1))
        root.bind("<Right>", lambda event: self.show(self.index + 1))
        root.bind("<KeyPress>", self.key)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.show(0)

    def show(self, index):
        self.release()
        self.save()
        self.index = index % len(self.images)
        self.info = self.images[self.index]
        with Image.open(self.folder / self.info.image_name) as image:
            self.image = image.convert("RGB")
        self.state = self.states.loc[self.info.image_name].to_dict()
        self.show_status()
        self.root.update_idletasks()
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.zoom = float(np.clip(0.95 * min(width / self.image.width, height / self.image.height), MIN_ZOOM, MAX_ZOOM))
        self.offset = (width - self.image.width * self.zoom) / 2, (height - self.image.height * self.zoom) / 2
        self.redraw()

    def save(self):
        if self.changed:
            self.states.loc[self.info.image_name] = pd.Series(self.state)
            self.measurements[self.info.image_name] = self.measure(self.info, self.state)
            save_table(self.states, self.output / "annotation_state.csv")
            self.save_measurements()
            self.changed = False

    def save_measurements(self):
        measured = {name: values for name, values in self.measurements.items() if values is not None}
        save_table(pd.DataFrame.from_dict(measured, orient="index", columns=list(VARIABLES)), self.output / "measurements.csv", index_label="image_id")

    @staticmethod
    def measure(image, state):
        """(PA, FL, MT), or None if the annotation is not complete."""
        return None if missing_part(state) else measure(state, image.roi_left, image.roi_right, image.px_per_cm, image.pixel_aspect)[:3]

    def show_status(self, text=""):
        if self.output is not None:
            self.status.set(text)

    def close(self):
        self.release()
        self.save()
        self.root.destroy()

    def change(self, **values):
        if self.output is not None and values:
            self.state.update(values)
            self.changed = True
            self.show_status()
            self.redraw(fast=True)

    def copy_previous(self):
        """Replace the annotation by that of the previous image, with very small random changes. Intended for the frames of a video."""
        self.release()
        previous = self.images[self.index - 1]
        state = self.states.loc[previous.image_name].to_dict()
        if self.index == 0:
            problem = "This is the first image, there is no previous one."
        elif missing_part(state):
            problem = f"Nothing was copied: the annotation of {previous.image_name} is not complete."
        elif not same_geometry(previous, self.info):
            problem = f"Nothing was copied: {previous.image_name} has another scale, pixel aspect or region of interest."
        else:
            self.change(**copied_state(state, self.info, self.image.height, self.random))
            self.show_status(f"Copied from {previous.image_name} with very small random changes. Adjust the annotation to this image.")
            return
        self.root.bell()
        self.show_status(problem)

    # ------------------------------------------------------------------------ mouse and keys
    def press(self, event):
        x, y = (event.x - self.offset[0]) / self.zoom, (event.y - self.offset[1]) / self.zoom
        self.start_pan(event)
        if self.output is not None and (part := missing_part(self.state)):
            self.drawn = part, (x, y)
            return
        names = hit(self.state, self.info, x, y, GRAB_RADIUS / self.zoom) if self.output is not None else None
        self.dragged = {name: self.state[name] - y for name in names} if names else None
        self.fascicle = hit_fascicle(self.state, self.info, x, y, GRAB_RADIUS / self.zoom) if self.output is not None and not names else None

    def start_pan(self, event):
        self.pan_start = event.x - self.offset[0], event.y - self.offset[1]

    def pan(self, event):
        self.offset = event.x - self.pan_start[0], event.y - self.pan_start[1]
        self.redraw(fast=True)

    def drag(self, event):
        if self.drawn is not None:
            end = (event.x - self.offset[0]) / self.zoom, (event.y - self.offset[1]) / self.zoom
            self.change(**drawn_values(self.state, self.info, self.image.height, *self.drawn, end))
        elif self.fascicle is not None:
            start, (dx, dy) = self.fascicle
            x, y = (event.x - self.offset[0]) / self.zoom + dx, (event.y - self.offset[1]) / self.zoom + dy
            self.change(**fascicle_through(self.state, self.info, start, x, y, bend=bool(event.state & 0x1)))
        elif self.dragged is None:
            self.pan(event)
        else:
            y, start = (event.y - self.offset[1]) / self.zoom, self.dragged.values()
            y = float(np.clip(y, -min(start), self.image.height - 1 - max(start)))  # the line stays inside the image
            self.change(**{name: y + s for name, s in self.dragged.items()})

    def release(self):
        if self.drawn is not None and self.drawn[0] == "deep" and not missing_part(self.state) == "deep":
            state = self.state
            if state["deep_y_left"] + state["deep_y_right"] < state["sup_y_left"] + state["sup_y_right"]:  # drawn in the other order
                self.change(**{f"{a}_y_{side}": state[f"{b}_y_{side}"] for a, b in (("sup", "deep"), ("deep", "sup")) for side in ("left", "right")})
        self.dragged = self.fascicle = self.drawn = None

    def wheel(self, event):
        self.change_zoom(1 if event.delta > 0 or event.num == 4 else -1, event.x, event.y)

    def change_zoom(self, step, x, y):
        new = float(np.clip(self.zoom * 1.1 ** step, MIN_ZOOM, MAX_ZOOM))
        self.offset = tuple(p - (p - o) * new / self.zoom for p, o in zip((x, y), self.offset))
        self.zoom = new
        self.redraw(fast=True)

    def key(self, event):
        if event.keysym in ("plus", "equal", "KP_Add", "minus", "KP_Subtract"):
            self.change_zoom(-1 if event.keysym in ("minus", "KP_Subtract") else 1, self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2)
        elif event.keysym in ("c", "C") and self.output is not None:
            self.copy_previous()
        elif missing_part(self.state):
            return
        elif event.keysym == "0":
            self.change(fascicle_curvature_per_mm=0.0)
        elif event.keysym in ("f", "F"):
            self.change(pennation_deg=-self.state["pennation_deg"])

    # ------------------------------------------------------------------------ drawing
    def redraw(self, fast=False):
        """Draw everything. Fast drawing uses a coarse image and is followed by a smooth one when the mouse rests."""
        if self.pending_redraw:
            self.root.after_cancel(self.pending_redraw)
        self.pending_redraw = self.root.after(140, self.redraw) if fast else None
        canvas, info = self.canvas, self.info
        canvas.delete("all")
        self.draw_image(fast)

        def screen(points):
            return [(x * self.zoom + self.offset[0], y * self.zoom + self.offset[1]) for x, y in points]

        canvas.create_rectangle(*screen([(info.roi_left, info.roi_top), (info.roi_right, info.roi_bottom)]), outline="#ffe600")
        part = missing_part(self.state)
        for line in fascicle_lines(self.state, info).values() if part is None else ():
            canvas.create_line(*screen(line), fill="#a94eff", width=2)
        for name in {"sup": (), "deep": ("sup",)}.get(part, ("sup", "deep")):
            ends = screen([(info.roi_left, self.state[f"{name}_y_left"]), (info.roi_right, self.state[f"{name}_y_right"])])
            canvas.create_line(*ends, fill="#ff1f1f", width=3)
            for x, y in ends if self.output is not None else ():
                canvas.create_oval(x - 7, y - 7, x + 7, y + 7, fill="white", outline="black")
        (x, y), (_, y_cm) = screen([(info.roi_right + 10, info.roi_top), (0, info.roi_top + info.px_per_cm)])
        canvas.create_line(x, y, x, y_cm, fill="white", width=4)
        canvas.create_text(x + 8, (y + y_cm) / 2, text="1 cm", anchor="w", fill="white")

        if part is None:
            pa, fl, mt = self.measure(info, self.state)
            values = f"PA {pa:.2f}°   FL {fl:.2f} mm   MT {mt:.2f} mm   curvature {self.state['fascicle_curvature_per_mm']:+.5f} / mm"
            text = VIEW_HELP if self.output is None else EDIT_HELP
        else:
            values = "The annotation is not complete." if self.output is None else f"Draw a line with the left mouse button: {PARTS[part]}"
            text = VIEW_HELP if self.output is None else DRAW_HELP
        text = (f"{info.image_name} ({self.index + 1}/{len(self.images)}), group {info.group}, pixel aspect {info.pixel_aspect:.3f}\n"
                f"{values}\n{text}")
        label = canvas.create_text(16, 14, anchor="nw", text=text, fill="white")
        left, top, right, bottom = canvas.bbox(label)
        canvas.create_rectangle(left - 6, top - 5, right + 6, bottom + 5, fill="#101010", outline="")
        canvas.lift(label)

    def draw_image(self, fast):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        left, top = (max(0, int(-o // self.zoom)) for o in self.offset)
        right = min(self.image.width, int(np.ceil((width - self.offset[0]) / self.zoom)))
        bottom = min(self.image.height, int(np.ceil((height - self.offset[1]) / self.zoom)))
        if right > left and bottom > top:
            size = max(1, round((right - left) * self.zoom)), max(1, round((bottom - top) * self.zoom))
            part = self.image.resize(size, Image.Resampling.NEAREST if fast else Image.Resampling.BILINEAR, box=(left, top, right, bottom))
            self.photo = ImageTk.PhotoImage(part, master=self.canvas)  # has to be kept as long as it is shown
            self.canvas.create_image(left * self.zoom + self.offset[0], top * self.zoom + self.offset[1], anchor="nw", image=self.photo)


def load_own_images(folder):
    """Table of the images in a folder, with the same checks and values as in a normal run of ``run_inference.py`` -> (table, problems)"""
    from input_images import load_images, shown  # needs PyTorch, which takes a few seconds and is not used for the challenge images

    images, recognised, problems = load_images(folder, OUTPUT / "viewer")
    if recognised:
        print(f"{len(recognised)} of {len(images)} images look like the original test images of the challenge, so the values of these screen layouts are used. "
              f"Check them in {shown(OUTPUT / 'viewer' / 'previews')}/: the blue lines have to be 1 cm apart, and the red box has to contain only the ultrasound image.")
    rows = [dict(image_name=image.name, px_per_cm=image.px_per_cm, pixel_aspect=image.pixel_aspect, group=image.group,
                 **dict(zip(("roi_left", "roi_top", "roi_right", "roi_bottom"), image.roi))) for image in images]
    return pd.DataFrame(rows), problems if problems or rows else [f"no images were found in {folder}"]


def main():
    sets = sorted(p.parent.name for p in REFERENCES.glob("*/annotation_state.csv"))
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("set", nargs="?", choices=sets, help=f"folder of the annotations to show, default {REFERENCE}")
    parser.add_argument("--edit", metavar="NAME", help="change the annotations and save them in a folder with this name")
    parser.add_argument("--empty", action="store_true", help="with --edit: start without any annotation instead of a copy")
    parser.add_argument("--images", type=Path, metavar="FOLDER", help="use the images in this folder instead of the challenge images; a new --edit folder then starts empty")
    arguments = parser.parse_args()
    if arguments.edit in (REFERENCE, "..") or (arguments.edit and Path(arguments.edit).name != arguments.edit):
        parser.error("--edit needs a new name; the published annotations are not overwritten")
    if arguments.empty and (not arguments.edit or arguments.set):
        parser.error("--empty needs --edit, and cannot be combined with annotations to start from")
    if arguments.images and not arguments.edit and not arguments.set:
        parser.error("--images needs --edit NAME, or the name of the annotations to show")
    if arguments.images:
        folder = arguments.images.resolve()
        images, problems = load_own_images(folder)
        if problems:
            parser.error("\n".join(["these problems have to be corrected first:", *(f"- {problem}" for problem in problems)]))
    else:
        folder, images = IMAGES, pd.read_csv(REFERENCES / "challenge_images.csv", float_precision="round_trip")
        missing = [name for name in images.image_name if not (IMAGES / name).is_file()]
        if missing:
            parser.error(f"{len(missing)} of {len(images)} images are missing in {IMAGES}, for example {missing[0]}")
    output = REFERENCES / arguments.edit if arguments.edit else None
    source = REFERENCES / (arguments.set or REFERENCE)
    if output is not None and (output / "annotation_state.csv").exists():
        print(f"Continuing with the annotations in {output}; " + ("--empty has no effect." if arguments.empty else f"{source.name} is not loaded."))
        source = output
    elif arguments.empty or (arguments.images and not arguments.set):
        source = None
    states = load_states(source) if source else empty_states(images.image_name)
    without_image = states.index.difference(images.image_name)
    if len(without_image) == len(states):
        parser.error(f"{source} has no annotation of any image in {folder}; --images gives the folder of the images")
    if len(without_image):
        print(f"{len(without_image)} annotations in {source} belong to images that are not in {folder}. They are kept, but neither shown nor measured.")
    new = images.image_name[~images.image_name.isin(states.index)]
    if len(new):
        states = pd.concat([states, empty_states(new)])
    root = tk.Tk()
    Viewer(root, images, states, output, folder)
    root.mainloop()


if __name__ == "__main__":
    main()
