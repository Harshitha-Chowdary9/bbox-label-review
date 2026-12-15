# bbox-label-review

Tools for checking bounding-box annotations on an image dataset: validate boxes, compare two annotators with IoU matching, convert to YOLO format, and render review overlays.

**Learning project, written with an AI assistant.** Images are *synthetic* (generated with PIL: grey surface texture with "scratch" and "dent" marks), and the two annotators are simulated with different jitter, miss and label-flip rates. It demonstrates the QA workflow, it is not a real dataset.

## What it does
- `boxes.py` - `Box`, IoU, `validate` (unknown class, zero/negative size, outside image, too small), YOLO conversion both ways.
- `compare.py` - greedy one-to-one IoU matching; per-image box F1, mean IoU, label agreement on matched boxes, list of label conflicts, boxes missed by one annotator.
- `synth.py` - synthetic image and noisy-annotator generator.
- `cli.py demo` - writes images, YOLO labels, review overlays (annotator A green, B red) and prints per-image agreement.

## Run
```
pip install -r requirements-dev.txt
PYTHONPATH=src python3 -m bboxqa.cli demo --out out --n 12
pytest
```
The demo writes the synthetic images, YOLO labels and review overlays to `out/`.
Tests and a GitHub Actions CI run on every push.

## Why these checks
Box disagreements usually come from three causes: one annotator missed an object, boxes are loosely drawn (low IoU), or the class differs on the same object. The report separates the three so guideline fixes can target the right one.
