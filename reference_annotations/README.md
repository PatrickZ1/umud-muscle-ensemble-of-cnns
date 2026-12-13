# Reference annotations

`reference_annotation/` contains annotations of the 309 challenge images. The ensemble was fitted to their measurements. A normal run of `run_inference.py` does not use them, because the fitted ensemble is stored in `ensemble/final_b.json`; with the option `--fit-ensemble`, the script measures the annotations and fits the ensemble again.

## Origin of the annotations

The reference annotation `reference_annotation` was created by myself (Patrick Ziegler) by manually annotating the test set images with a new editor (see [Viewer and editor](#viewer-and-editor)). Annotations in this format can be shown and changed with `view_annotations.py`, see [Viewer and editor](#viewer-and-editor). This editor is deliberately different and simpler from the labelling tool used for the training images, as to not overfit the ensemble to my manual annotation bias. Furthermore, this reference annotation is only used to calibrate the ensemble (thus a per image inaccuracy does not matter that much). See [Measurement](#measurement) for details on how the measurements are computed and why they were chosen this way.

## Files

`reference_annotation/annotation_state.csv` describes each image by six numbers:

| column | meaning |
|---|---|
| `image_name` | file name, as in `challenge_images.csv` |
| `sup_y_left`, `sup_y_right` | row of the superficial aponeurosis at the left and right border of the region of interest (px, counted from the top of the image) |
| `deep_y_left`, `deep_y_right` | the same for the deep aponeurosis (px) |
| `pennation_deg` | angle between the fascicles and the deep aponeurosis; the sign gives the direction in which they lean |
| `fascicle_curvature_per_mm` | curvature of the fascicles, which are circular arcs (1/mm) |

`challenge_images.csv` has one row per image. It is used to measure the annotations, to show them, and for the new fit of the ensemble, where the checksums identify the images:

| column | meaning |
|---|---|
| `image_name`, `sha256` | original file name and checksum of the file |
| `px_per_cm` | vertical scale (px rows per cm) |
| `pixel_aspect` | horizontal px per cm divided by vertical px per cm |
| `roi_left`, `roi_top`, `roi_right`, `roi_bottom` | region of interest (px) |
| `group` | device group A to E |

## Viewer and editor

`view_annotations.py` in the top folder shows the annotations on the images, together with their PA, FL and MT. The images must be in `data/images/` under their original names. The program needs Tkinter, which is part of most Python installations; on Debian or Ubuntu it is the package `python3-tk`.

```
python view_annotations.py
python view_annotations.py --edit my_annotations
python view_annotations.py --edit my_annotations --empty
```

The first command only shows the annotations. The second one starts from a copy of them and saves every change to `reference_annotations/my_annotations/`; the published annotations are never changed. If this folder exists, the editor continues with it (also with `--empty`), and `python view_annotations.py my_annotations` shows it. With `--empty`, a new folder starts without any annotation instead of a copy. The left and right arrow keys change the image.

| action in the editor | effect |
|---|---|
| drag an aponeurosis or one of its ends | moves the line or the end |
| drag a fascicle | pennation angle; the fascicle follows the mouse and keeps its start on the deep aponeurosis |
| Shift + drag a fascicle | curvature of the fascicles; the key 0 makes them straight |
| key F | fascicles lean to the other side |
| key C, or the button *Copy previous image* | replaces the annotation by that of the previous image, with very small random changes ([videos](#videos)) |
| mouse wheel, or the keys + and − | zoom |
| drag with the middle mouse button | moves the image |

In the folder of the changed annotations, the editor also writes `measurements.csv` with PA, FL and MT of all images with a complete annotation, in the format of the predictions.

### Annotating new images

With `--images`, the editor opens the images of another folder, and a new set of annotations starts empty:

```
python view_annotations.py --edit my_annotations --images my_images
python view_annotations.py my_annotations --images my_images
```

The second command only shows the result. The scale, the pixel aspect and the region of interest are needed for every image. They are obtained as in `run_inference.py`, from the known screen layouts or from the table `my_images/image_info.csv` ([README.md](../README.md#screen-layouts-and-other-images)). If values are missing, the program writes the table with empty rows and stops. In the window, check that the yellow rectangle contains only the ultrasound image and that the white bar is 1 cm long; `output/viewer/previews/` has the same pictures as a normal run. After a correction of the table, start the editor again; it then updates `measurements.csv`.

In an image without annotation, the program asks for three lines. Press the left mouse button at one end, and release it at the other:

1. the lower edge of the superficial aponeurosis,
2. the upper edge of the deep aponeurosis,
3. one typical fascicle, from which the pennation angle is taken. The fascicles are straight at first.

The aponeuroses are extended to the borders of the region, and may be drawn in either order. Afterwards, everything can be moved as described above. An image without all three lines has empty cells in `annotation_state.csv` and no row in `measurements.csv`.

`measurements.csv` can be used as reference for `evaluate.py` and for a fit of the ensemble ([docs/extending.md](../docs/extending.md)).

### Videos

Consecutive frames of a video differ only little. The key C copies the annotation of the previous image, which then only needs to be adjusted. Images are sorted by name, so number the frames with leading zeros. Each copied value gets a small normally distributed random change, with a standard deviation of 0.05 mm for the ends of the aponeuroses, 0.1° for the pennation angle and 0.00002 / mm for the curvature; straight fascicles stay straight. The copy replaces an existing annotation. It is refused if the previous image has no complete annotation, or another scale, pixel aspect or region of interest.

The random changes only avoid identical values. A copy that was not adjusted to its image is not an independent measurement.

## Labels for the training

Labels of the training images are drawn with another program, the [labelling tool](../dataset/labelling_tool/README.md).

## Measurement

The measurement in `inference/annotation.py` uses the scale and the pixel aspect of the image. MT is the mean vertical distance between the two aponeuroses, and PA is the absolute value of `pennation_deg`. FL is the mean length of 100 arcs that start on the deep aponeurosis and end on the superficial aponeurosis, which is extended beyond the image where necessary. The third of the deep aponeurosis towards which the fascicles lean is left out.

Annotations with curved instead of straight fascicles gave me slightly better visual fits for some images, which show clearly curved fascicles. This idea was suggested by Claude Code. Although the host has confirmed that the test images are annotated with straight lines for the individual fascicles, test submissions of manual annotations with different measurement methods (distance between the endpoints, linear fit to the curve, arc length of the curve) showed the best score for the arc length. The submissions of these manual annotations were never used in the ensemble pool, nor for other decisions apart from the reference annotation; only the reference annotation is used to fit the ensemble weights and corrections, as explicitly allowed by the competition host.
