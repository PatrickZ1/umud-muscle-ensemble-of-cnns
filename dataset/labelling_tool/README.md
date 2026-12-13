# Labelling tool

With this tool we drew the aponeurosis lines and fascicle segments in [`../manual/annotations/`](../manual/annotations). It opens a folder of images and stores one JSON file per image:

```
python dataset/labelling_tool/label_images.py IMAGE_FOLDER ANNOTATION_FOLDER
```

The commands on this page are started from the top folder of the repository, so `my_images` is the same folder as in [docs/extending.md](../../docs/extending.md).

It needs no GPU, only NumPy, OpenCV and Pillow (`pip install -r dataset/labelling_tool/requirements.txt`) and Tkinter, which is part of most Python installations (on Debian and Ubuntu: `sudo apt install python3-tk`). Every change is saved at once, and existing annotation files are loaded. With `--aponeurosis-masks FOLDER` and `--fascicle-masks FOLDER`, masks with the same file names as the images are shown in red. Images with an aponeurosis mask need no aponeurosis lines, so these cannot be edited there.

## Labelling new images

1. Put the images (png, jpg, tif or bmp) into one folder. Two images must not have the same name with different extensions, because the label file is named after the image: the labels of `scan_01.png` are in `scan_01.json`. The images are shown in the order of their names, so number the frames of a video with leading zeros.
2. Start the tool with this folder and a folder for the labels, for example `python dataset/labelling_tool/label_images.py my_images my_labels`. The folder for the labels is created if it does not exist.
3. Press `A` and draw both aponeuroses: click points from one side of the image to the other, first along the lower edge of the superficial aponeurosis, then along the upper edge of the deep one. The points are joined by straight lines, so a curved edge needs more points. Draw only the part that you can see.
4. Press `F` and draw fascicles, each with two clicks at the ends of a straight and clearly visible piece. A fascicle does not have to reach the aponeuroses.
5. Go to the next image with the right arrow. `U` finds images that are not finished. To continue later, start the tool again with the same two folders.

Label the images at their final size: the coordinates do not fit any more if an image is cropped, scaled or mirrored afterwards. The tool only stores the positions; it does not know the scale and does not measure PA, FL or MT. For this, use the [editor of the reference annotations](../../reference_annotations/README.md#annotating-new-images).

[`../build_own_dataset.py`](../build_own_dataset.py) turns images and labels into training data; [docs/extending.md](../../docs/extending.md#training-with-own-labels) describes the steps.

## Controls

There are two modes, one for the aponeuroses and one for the fascicles.

| input | aponeuroses | fascicles |
|---|---|---|
| click | add a point | first or second end of a straight segment |
| drag a point | move it | move it |
| `Delete` or `Backspace` | delete the point under the mouse | delete the segment under the mouse |

An image has at most two aponeuroses. A click near a line inserts a point there, and a click beyond one of its ends extends it if this continues its course. Any other click starts the second line; if there are two lines already, it moves the image. We drew the edges that face the muscle: the lower edge of the superficial and the upper edge of the deep aponeurosis.

| key | action |
|---|---|
| `A`, `F` | edit aponeuroses or fascicles |
| left and right arrow | other image |
| `U` | first image in which labels of the current mode are missing (two aponeuroses or one fascicle) and that has no mask |
| `C` | replace the labels of the current mode by those of the previous image |
| `T` | the same, and move the labels with the tissue (optical flow); only useful for consecutive frames of a video, and the result should be checked |
| `Esc` | cancel a segment that has only one end |
| mouse wheel, middle mouse button | zoom, move the image |

## File format

```json
{"aponeuroses": [[[x, y], [x, y], ...], [[x, y], ...]],
 "fascicles": [[[x, y], [x, y]], ...]}
```

All coordinates are `[x, y]` in pixels of the image file. The origin is the upper left corner of the image, x increases to the right and y downwards.

| key | content |
|---|---|
| `aponeuroses` | no, one or two lines. Each is a list of at least two points, which the tool sorts by x, and describes the edge that faces the muscle. Between two points the edge is a straight line; beyond the first and the last point it has no label |
| `fascicles` | any number of segments, each with exactly two ends in any order. A segment shows the direction of a fascicle where it is visible, not its whole length. Only some fascicles are labelled |

**The order of the two aponeuroses is not fixed.** They are stored in the order in which they were drawn, and in more than a third of our files the deep one comes first. The superficial one is the line with the smaller mean y. In one of our files (`f0468.json`), the points run from right to left. Our code sorts lines and points when it reads the files; other programs have to do the same.

An empty list means that nothing was labelled, not that the structure is missing in the image. The files without aponeuroses belong to images for which a mask of the aponeuroses exists.
