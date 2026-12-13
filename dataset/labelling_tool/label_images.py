"""Draw aponeurosis lines and fascicle segments on ultrasound images.

    python label_images.py IMAGE_FOLDER ANNOTATION_FOLDER [--aponeurosis-masks FOLDER] [--fascicle-masks FOLDER]

README.md describes the controls and the file format.
"""

import argparse
import json
import math
import os
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageTk

IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
GRAB_RADIUS, HOVER_RADIUS = 16, 28  # screen px: distance at which a click takes a point, and at which Delete finds one
MIN_ZOOM, MAX_ZOOM = 0.1, 10.0
HELP = "A aponeuroses | F fascicles | U next open image | C copy previous | T track previous | Del delete | Esc cancel | arrows: other image"


# ------------------------------------------------------------------------------------------------ files
def load_labels(path):
    """{"aponeuroses": lines, "fascicles": segments}; a line is a list of [x, y] points in px of the image, sorted by x."""
    if not path.exists():
        return {"aponeuroses": [], "fascicles": []}
    labels = json.loads(path.read_text())
    return {"aponeuroses": [sorted(line) for line in labels["aponeuroses"]], "fascicles": labels["fascicles"]}


def save_labels(path, labels):
    """One line or segment per row of the file. Aponeuroses with a single point are unfinished and not saved."""
    rows = {"aponeuroses": [sorted(line) for line in labels["aponeuroses"] if len(line) > 1], "fascicles": labels["fascicles"]}
    text = ",\n ".join(f'"{key}": [' + (",\n" + " " * (len(key) + 6)).join(map(json.dumps, lines)) + "]" for key, lines in rows.items())
    temporary = path.with_suffix(".tmp")
    temporary.write_text("{" + text + "}\n")
    os.replace(temporary, path)


# ------------------------------------------------------------------------------------------------ geometry
def project(point, start, end):
    """Nearest point on the segment from start to end."""
    (x, y), (x0, y0), (x1, y1) = point, start, end
    length2 = (x1 - x0) ** 2 + (y1 - y0) ** 2
    t = 0.0 if length2 == 0 else min(max(((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / length2, 0.0), 1.0)
    return [x0 + t * (x1 - x0), y0 + t * (y1 - y0)]


def bend(point, end, neighbour):
    """Angle (deg) at the end of a line between a new point and the line: 180 continues the line straight on."""
    a, b = np.subtract(point, end), np.subtract(neighbour, end)
    length = np.hypot(*a) * np.hypot(*b)
    return 0.0 if length == 0 else math.degrees(math.acos(min(max(float(a @ b) / length, -1.0), 1.0)))


def add_point(lines, point, radius):
    """Add a clicked point to the aponeuroses (at most two lines) -> its position (line, index), or None if it belongs to neither.

    Close to a line, the point is inserted there. Beyond the ends of a line, it extends the line. Otherwise it starts the second line."""
    for line in lines:
        line.sort()
    for i, line in enumerate(lines):
        if len(line) == 1:  # a new line always gets its second point
            line.append(point)
            line.sort()
            return i, line.index(point)
    near, beyond = [], []
    for i, line in enumerate(lines):
        if point[0] < line[0][0]:
            beyond.append((bend(point, line[0], line[1]), i, 0))
        elif point[0] > line[-1][0]:
            beyond.append((bend(point, line[-1], line[-2]), i, len(line)))
        else:
            j = next(j for j in range(1, len(line)) if point[0] <= line[j][0])
            projected = project(point, line[j - 1], line[j])
            if math.dist(point, projected) <= radius:
                near.append((math.dist(point, projected), i, j, projected))
    if near:
        _, i, j, projected = min(near)
        lines[i].insert(j, projected)
        return i, j
    if len(lines) < 2 and not (beyond and beyond[0][0] >= 135):
        lines.append([point])
        return len(lines) - 1, 0
    if beyond:
        _, i, j = max(beyond, key=lambda b: b[0])
        lines[i].insert(j, point)
        return i, j
    return None


def track(previous, current, points):
    """Move points from one image to the next with dense optical flow."""
    flow = cv2.calcOpticalFlowFarneback(previous, current, None, pyr_scale=0.5, levels=3, winsize=21, iterations=3, poly_n=5,
                                        poly_sigma=1.2, flags=0)
    x, y = np.asarray(points, np.float32).T
    moved = np.stack([a + cv2.remap(flow[..., i], x[:, None], y[:, None], cv2.INTER_LINEAR)[:, 0] for i, a in enumerate((x, y))], -1)
    height, width = current.shape
    return [[float(a), float(b)] for a, b in np.clip(moved, 0, (width - 1, height - 1))]


# ------------------------------------------------------------------------------------------------ window
class LabellingTool:
    def __init__(self, root, images, annotations, aponeurosis_masks=None, fascicle_masks=None):
        self.root, self.images, self.annotations = root, images, annotations
        self.mask_folders = {"aponeuroses": aponeurosis_masks, "fascicles": fascicle_masks}
        self.index, self.mode = 0, "aponeuroses"
        self.zoom, self.offset = 1.0, (0.0, 0.0)
        self.pending_redraw = None

        root.title("Aponeurosis and fascicle labels")
        root.geometry("1400x900")
        bar = tk.Frame(root)
        bar.pack(fill=tk.X)
        self.buttons = {}
        for text, command in (("Aponeuroses", lambda: self.set_mode("aponeuroses")), ("Fascicles", lambda: self.set_mode("fascicles")),
                              ("Next open image", self.next_open), ("Copy previous", self.copy_previous), ("Track previous", self.track_previous)):
            self.buttons[text] = tk.Button(bar, text=text, command=command)
            self.buttons[text].pack(side=tk.LEFT, padx=3, pady=4)
        self.status = tk.StringVar()
        tk.Label(bar, textvariable=self.status, anchor="w").pack(side=tk.LEFT, padx=12)
        self.canvas = tk.Canvas(root, bg="#181818", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        for event, handler in (("<Configure>", lambda e: self.redraw()), ("<ButtonPress-1>", self.press), ("<B1-Motion>", self.drag),
                               ("<ButtonRelease-1>", self.release), ("<Motion>", self.move), ("<ButtonPress-2>", self.start_pan),
                               ("<B2-Motion>", self.drag), ("<ButtonRelease-2>", self.release), ("<MouseWheel>", self.wheel),
                               ("<Button-4>", self.wheel), ("<Button-5>", self.wheel)):
            self.canvas.bind(event, handler)
        for keys, action in ((("Left",), lambda: self.show(self.index - 1)), (("Right",), lambda: self.show(self.index + 1)),
                             (("Escape",), self.cancel), (("BackSpace", "Delete"), self.delete),
                             (("a", "A"), lambda: self.set_mode("aponeuroses")), (("f", "F"), lambda: self.set_mode("fascicles")),
                             (("u", "U"), self.next_open), (("c", "C"), self.copy_previous), (("t", "T"), self.track_previous)):
            for key in keys:
                root.bind(f"<{key}>", lambda event, action=action: action())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.show(0)

    # ------------------------------------------------------------------------ images and files
    def label_file(self, index):
        return self.annotations / f"{self.images[index].stem}.json"

    def mask_file(self, index, kind):
        folder = self.mask_folders[kind]
        files = [folder / f"{self.images[index].stem}{t}" for t in IMAGE_TYPES] if folder else []
        return next((f for f in files if f.exists()), None)

    def show(self, index):
        """Save the current labels and open another image."""
        self.index = index % len(self.images)
        with Image.open(self.images[self.index]) as image:
            self.image = image.convert("RGB")
        self.labels = load_labels(self.label_file(self.index))
        self.overlays = {}
        for kind in self.mask_folders:
            path = self.mask_file(self.index, kind)
            if path:
                with Image.open(path) as image:
                    mask = image.convert("L").point(lambda v: 107 if v > 127 else 0)
                mask = mask.filter(ImageFilter.MaxFilter(3)) if kind == "fascicles" else mask
                self.overlays[kind] = Image.new("RGBA", self.image.size, (220, 30, 35, 0))
                self.overlays[kind].putalpha(mask.resize(self.image.size, Image.Resampling.NEAREST))
        self.reset_interaction()
        self.root.update_idletasks()
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.zoom = min(max(0.95 * min(width / self.image.width, height / self.image.height), MIN_ZOOM), MAX_ZOOM)
        self.offset = (width - self.image.width * self.zoom) / 2, (height - self.image.height * self.zoom) / 2
        self.redraw()

    def save(self):
        save_labels(self.label_file(self.index), self.labels)

    def reset_interaction(self):
        self.dragged = None  # "view" or the position of the dragged point: (line, index)
        self.hovered = None  # aponeurosis point (line, index) or fascicle number under the mouse
        self.first_point = None  # first end of a new fascicle
        self.mouse = [0.0, 0.0]

    def locked(self):
        """Existing aponeurosis masks are only shown."""
        return self.mode == "aponeuroses" and "aponeuroses" in self.overlays

    def is_open(self, index):
        """Whether the labels of the current mode are missing."""
        n = len(load_labels(self.label_file(index))[self.mode])
        return self.mask_file(index, self.mode) is None and n < (2 if self.mode == "aponeuroses" else 1)

    def next_open(self):
        index = next((i for i in range(len(self.images)) if self.is_open(i)), None)
        if index is None:
            self.root.bell()
        else:
            self.show(index)

    def previous_lines(self):
        return load_labels(self.label_file(self.index - 1))[self.mode] if self.index > 0 and not self.locked() else []

    def copy_previous(self):
        lines = self.previous_lines()
        if lines:
            self.labels[self.mode] = lines
            self.save()
            self.reset_interaction()
            self.redraw()

    def track_previous(self):
        """Labels of the previous image, moved along with the tissue. Only useful for consecutive frames of a video."""
        lines = self.previous_lines()
        with Image.open(self.images[self.index - 1]) as image:
            previous = np.asarray(image.convert("RGB").convert("L"))
        current = np.asarray(self.image.convert("L"))
        if lines and previous.shape == current.shape:
            self.labels[self.mode] = [track(previous, current, line) for line in lines]
            self.save()
            self.reset_interaction()
            self.redraw()

    def set_mode(self, mode):
        self.mode = mode
        self.reset_interaction()
        self.redraw()

    def cancel(self):
        self.reset_interaction()
        self.redraw()

    def close(self):
        self.root.destroy()

    # ------------------------------------------------------------------------ mouse
    def to_image(self, event):
        return [(event.x - self.offset[0]) / self.zoom, (event.y - self.offset[1]) / self.zoom]

    def to_screen(self, point):
        return point[0] * self.zoom + self.offset[0], point[1] * self.zoom + self.offset[1]

    def nearest_point(self, point, radius):
        """Position (line, index) of the nearest labelled point within ``radius`` screen px."""
        points = [(math.dist(point, p), (i, j)) for i, line in enumerate(self.labels[self.mode]) for j, p in enumerate(line)]
        return min(((d, where) for d, where in points if d <= radius / self.zoom), default=(0, None))[1]

    def press(self, event):
        point = self.mouse = self.to_image(event)
        if self.locked():
            return self.start_pan(event)
        lines = self.labels[self.mode]
        unfinished = self.mode == "aponeuroses" and any(len(line) == 1 for line in lines)
        self.dragged = None if unfinished or self.first_point else self.nearest_point(point, GRAB_RADIUS)
        if self.dragged is None and self.mode == "aponeuroses":
            self.dragged = add_point(lines, point, GRAB_RADIUS / self.zoom)
            if self.dragged is None:
                return self.start_pan(event)
            self.save()
        elif self.dragged is None and self.first_point is None:
            self.first_point = point
        elif self.dragged is None:
            lines.append([self.first_point, point])
            self.first_point = None
            self.save()
        self.redraw()

    def start_pan(self, event):
        self.dragged, self.pan_start = "view", (event.x - self.offset[0], event.y - self.offset[1])

    def drag(self, event):
        self.mouse = self.to_image(event)
        if self.dragged == "view":
            self.offset = event.x - self.pan_start[0], event.y - self.pan_start[1]
        elif self.dragged:
            line, index = self.dragged
            self.labels[self.mode][line][index] = self.mouse
        self.redraw(fast=True)

    def release(self, event):
        if self.dragged not in (None, "view"):
            if self.mode == "aponeuroses":
                self.labels[self.mode][self.dragged[0]].sort()
            self.save()
        self.dragged = None

    def move(self, event):
        self.mouse = self.to_image(event)
        self.hovered = None
        if self.mode == "aponeuroses" and not self.locked():
            self.hovered = self.nearest_point(self.mouse, HOVER_RADIUS)
        elif self.mode == "fascicles":
            distances = [(math.dist(self.mouse, project(self.mouse, *segment)), i) for i, segment in enumerate(self.labels["fascicles"])]
            self.hovered = min((d for d in distances if d[0] <= HOVER_RADIUS / self.zoom), default=(0, None))[1]
        if self.first_point:
            self.redraw(fast=True)

    def delete(self):
        """Delete the aponeurosis point or the fascicle under the mouse."""
        if self.hovered is None:
            return
        lines = self.labels[self.mode]
        if self.mode == "fascicles":
            del lines[self.hovered]
        else:
            line, index = self.hovered
            del lines[line][index]
            if not lines[line]:
                del lines[line]
        self.save()
        self.reset_interaction()
        self.redraw()

    def wheel(self, event):
        point = self.to_image(event)
        up = event.delta > 0 or event.num == 4
        self.zoom = min(max(self.zoom * (1.1 if up else 1 / 1.1), MIN_ZOOM), MAX_ZOOM)
        self.offset = event.x - point[0] * self.zoom, event.y - point[1] * self.zoom
        self.redraw(fast=True)

    # ------------------------------------------------------------------------ drawing
    def redraw(self, fast=False):
        """Draw everything. Fast drawing uses a coarse image and is followed by a smooth one when the mouse rests."""
        if self.pending_redraw:
            self.root.after_cancel(self.pending_redraw)
        self.pending_redraw = self.root.after(140, self.redraw) if fast else None
        self.canvas.delete("all")
        self.shown = [self.draw_image(layer, fast) for layer in (self.image, self.overlays.get(self.mode)) if layer]
        if not self.locked():
            self.draw_labels()
        name = f"{self.images[self.index].name} ({self.index + 1}/{len(self.images)})"
        self.status.set(f"{name}   {self.mode}" + (", only shown because a mask exists" if self.locked() else ""))
        self.canvas.create_text(12, 10, anchor="nw", text=HELP, fill="white")
        for text, mode in (("Aponeuroses", "aponeuroses"), ("Fascicles", "fascicles")):
            self.buttons[text].configure(relief=tk.SUNKEN if self.mode == mode else tk.RAISED)

    def draw_image(self, image, fast):
        """Draw the visible part of an image. The returned object has to be kept as long as the image is shown."""
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        left, top = (max(0, math.floor(-o / self.zoom)) for o in self.offset)
        right = min(image.width, math.ceil((width - self.offset[0]) / self.zoom))
        bottom = min(image.height, math.ceil((height - self.offset[1]) / self.zoom))
        if right <= left or bottom <= top:
            return None
        size = max(1, round((right - left) * self.zoom)), max(1, round((bottom - top) * self.zoom))
        part = image.resize(size, Image.Resampling.NEAREST if fast else Image.Resampling.BILINEAR, box=(left, top, right, bottom))
        photo = ImageTk.PhotoImage(part, master=self.canvas)
        self.canvas.create_image(*self.to_screen((left, top)), anchor="nw", image=photo)
        return photo

    def draw_labels(self):
        colours = ("#38e8ed", "#ffb340") if self.mode == "aponeuroses" else ("#d28cff",)
        for i, line in enumerate(self.labels[self.mode]):
            screen = [self.to_screen(p) for p in line]
            if len(line) > 1:
                self.canvas.create_line(*screen, fill=colours[i % len(colours)], width=3)
            for x, y in screen:
                self.canvas.create_oval(x - 5, y - 5, x + 5, y + 5, fill="white", outline="black")
        if self.first_point:
            self.canvas.create_line(*self.to_screen(self.first_point), *self.to_screen(self.mouse), fill="#d28cff", width=3, dash=(5, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("images", type=Path, help="folder with the images")
    parser.add_argument("annotations", type=Path, help="folder for the label files, one per image; existing files are loaded and changed")
    parser.add_argument("--aponeurosis-masks", type=Path, help="folder with existing masks to show, same file names as the images")
    parser.add_argument("--fascicle-masks", type=Path, help="the same for fascicles")
    arguments = parser.parse_args()
    for folder in (arguments.images, arguments.aponeurosis_masks, arguments.fascicle_masks):
        if folder and not folder.is_dir():
            parser.error(f"folder not found: {folder}")
    images = sorted(p for p in arguments.images.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not images:
        parser.error(f"no images in {arguments.images}")
    stems = [p.stem for p in images]
    if len(set(stems)) < len(stems):
        parser.error("two images have the same name with different extensions; they would share one label file")
    arguments.annotations.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    LabellingTool(root, images, arguments.annotations, arguments.aponeurosis_masks, arguments.fascicle_masks)
    root.mainloop()


if __name__ == "__main__":
    main()
