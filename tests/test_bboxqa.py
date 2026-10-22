import pytest
from bboxqa.boxes import Box, iou, validate, to_yolo, from_yolo
from bboxqa.compare import match, agreement
from bboxqa.synth import make_image, noisy_annotator


def test_iou_basic():
    a = Box("x", 0, 0, 10, 10)
    assert iou(a, a) == 1.0
    assert iou(a, Box("x", 20, 20, 30, 30)) == 0.0
    assert iou(a, Box("x", 5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_validate_catches_problems():
    probs = validate([Box("cat", 0, 0, 10, 10), Box("scratch", -5, 0, 10, 10),
                      Box("scratch", 5, 5, 5, 20), Box("scratch", 0, 0, 2, 50)], 100, 100, {"scratch"})
    assert len(probs) == 4
    assert validate([Box("scratch", 1, 1, 50, 50)], 100, 100, {"scratch"}) == []


def test_yolo_roundtrip():
    b = Box("dent", 20, 30, 60, 90)
    back = from_yolo(to_yolo(b, 200, 100, ["scratch", "dent"]), 200, 100, ["scratch", "dent"])
    assert back.label == "dent"
    assert (back.x1, back.y1, back.x2, back.y2) == pytest.approx((20, 30, 60, 90))


def test_matching_is_one_to_one():
    a = [Box("s", 0, 0, 10, 10)]
    b = [Box("s", 0, 0, 10, 10), Box("s", 1, 1, 10, 10)]
    pairs, oa, ob = match(a, b)
    assert len(pairs) == 1 and pairs[0][1] == 0 and ob == [1] and oa == []


def test_agreement_label_conflict_and_missed():
    a = [Box("scratch", 0, 0, 10, 10), Box("dent", 50, 50, 70, 70)]
    b = [Box("dent", 0, 0, 10, 10)]
    r = agreement(a, b)
    assert r["matched"] == 1 and r["missed_by_b"] == 1 and r["label_agreement"] == 0.0
    assert r["f1"] == pytest.approx(2 / 3)


def test_synthetic_pipeline_runs():
    img, truth = make_image(3)
    assert img.size == (320, 240) and truth
    ann = noisy_annotator(truth, 1, jitter=0, miss=0, flip=0)
    assert agreement(truth, ann)["f1"] == 1.0
