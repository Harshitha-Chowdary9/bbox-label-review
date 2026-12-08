# Study guide - interview questions this project prepares you for

Read this alongside the code. Every answer points at the file where you can
see the idea working.

## Core concepts

**Q: What is IoU and why is 0.5 the matching threshold?**
Intersection over Union: the overlap area of two boxes divided by their
union area (`iou` in `src/bboxqa/boxes.py`). 1.0 means identical, 0 means
disjoint. 0.5 is the conventional "same object" cutoff in detection work
(it is the PASCAL VOC convention): above it the annotators saw the same
thing and drew it with different tightness; below it they probably meant
different objects.

**Q: How do you match two annotators' boxes on one image?**
`match` in `src/bboxqa/compare.py`: compute IoU for every A/B box pair,
sort descending, and greedily take pairs above threshold, skipping boxes
already used - so each box matches at most one partner. Greedy is not
globally optimal (that would be Hungarian assignment), but it is simple,
fast, and fine at annotation densities; saying that trade-off out loud is
a good interview moment.

**Q: What does box-level F1 mean here?**
`agreement` treats a matched pair as a true positive, a box only A drew as
a false negative for B, and a box only B drew as a false positive, then
computes F1. It compresses "did both annotators find the same objects"
into one number per image, alongside mean IoU (how tightly they drew) and
label agreement on matched boxes (did they call it the same class).

## QA design

**Q: Disagreements come in three kinds - why separate them?**
Because the fixes differ. A box only one annotator drew = a miss (attention
or guideline coverage problem). Matched boxes with low IoU = loosely drawn
boxes (needs a drawing-precision rule). Matched boxes with different labels
= class confusion (the guideline's class definitions need a hard-case
example). The report separates all three (`label_conflicts`, `missed_by_*`,
mean IoU) so the guideline fix targets the actual cause.

**Q: What does `validate` catch before comparison even starts?**
`src/bboxqa/boxes.py`: unknown class names, zero/negative-size boxes, boxes
partly or fully outside the image, and boxes below a minimum size. Bad
input is rejected before it can pollute agreement metrics - same "strict
loader" principle as a text-annotation QA pipeline, one datatype over.

**Q: Why YOLO conversion both ways?**
`boxes.py` converts between absolute pixel boxes and YOLO's normalised
center-x/center-y/width/height format in both directions. Annotation tools
and training frameworks disagree on formats; a QA tool has to speak the
format the dataset actually ships in, and round-trip conversion is what
lets you verify no precision was lost.

## Framing for interviews

**Q: What does this project show?**
That you know annotation QA for object detection is measurable: validate
boxes, match annotators with IoU, report location F1, drawing tightness
(mean IoU) and label agreement separately, and render review overlays
(`cli.py demo`: annotator A green, B red) so a human can eyeball the exact
disagreements. That mirrors how real annotation QA teams work.

**Q: Honest limits?**
Stated in the README: learning project written with an AI assistant; images
are synthetic (PIL-generated textures with scratch/dent marks) and both
annotators are simulated with different jitter, miss and label-flip rates.
It demonstrates the QA workflow end to end; it is not a real dataset.
