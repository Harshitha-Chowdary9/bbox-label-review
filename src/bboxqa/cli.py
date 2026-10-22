"""python -m bboxqa.cli demo --out out/   -> images, YOLO labels, review overlays, agreement report."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import ImageDraw

from .boxes import to_yolo, validate
from .compare import agreement
from .synth import CLASSES, make_image, noisy_annotator

COLORS = {"A": (0, 160, 0), "B": (220, 40, 40)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bboxqa")
    p.add_argument("cmd", choices=["demo"])
    p.add_argument("--out", default="out")
    p.add_argument("--n", type=int, default=12)
    a = p.parse_args(argv)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels_A").mkdir(exist_ok=True)
    (out / "review").mkdir(exist_ok=True)
    tot = {"matched": 0, "missed": 0, "extra": 0, "conflicts": 0, "invalid": 0}
    for k in range(a.n):
        img, truth = make_image(k)
        A, B = noisy_annotator(truth, 100 + k), noisy_annotator(truth, 200 + k, jitter=5, miss=0.15, flip=0.1)
        w, h = img.size
        bad = validate(A, w, h, set(CLASSES)) + validate(B, w, h, set(CLASSES))
        tot["invalid"] += len(bad)
        img.save(out / "images" / f"img{k:03d}.png")
        (out / "labels_A" / f"img{k:03d}.txt").write_text(
            "\n".join(to_yolo(b, w, h, CLASSES) for b in A) + "\n")
        r = agreement(A, B)
        tot["matched"] += r["matched"]; tot["missed"] += r["missed_by_b"]
        tot["extra"] += r["extra_in_b"]; tot["conflicts"] += len(r["label_conflicts"])
        rv = img.copy(); d = ImageDraw.Draw(rv)
        for who, boxes in (("A", A), ("B", B)):
            for b in boxes:
                d.rectangle((min(b.x1, b.x2), min(b.y1, b.y2), max(b.x1, b.x2), max(b.y1, b.y2)), outline=COLORS[who], width=2)
                d.text((b.x1 + 2, b.y1 + 2), f"{who}:{b.label}", fill=COLORS[who])
        rv.save(out / "review" / f"img{k:03d}.png")
        print(f"img{k:03d}: F1={r['f1']:.2f} matched={r['matched']} missed_by_B={r['missed_by_b']} "
              f"extra_in_B={r['extra_in_b']} label_conflicts={r['label_conflicts']}")
    print("totals:", tot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
