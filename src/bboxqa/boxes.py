from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    label: str
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union else 0.0


def validate(boxes: list[Box], width: int, height: int, classes: set[str], min_side: float = 4.0) -> list[str]:
    """Return a list of problems (empty list means clean)."""
    problems = []
    for i, b in enumerate(boxes):
        if b.label not in classes:
            problems.append(f"box {i}: unknown class {b.label!r}")
        if b.x2 <= b.x1 or b.y2 <= b.y1:
            problems.append(f"box {i}: non-positive size")
            continue
        if b.x1 < 0 or b.y1 < 0 or b.x2 > width or b.y2 > height:
            problems.append(f"box {i}: outside {width}x{height} image")
        if min(b.x2 - b.x1, b.y2 - b.y1) < min_side:
            problems.append(f"box {i}: smaller than {min_side}px side")
    return problems


def to_yolo(b: Box, width: int, height: int, classes: list[str]) -> str:
    cx, cy = (b.x1 + b.x2) / 2 / width, (b.y1 + b.y2) / 2 / height
    w, h = (b.x2 - b.x1) / width, (b.y2 - b.y1) / height
    return f"{classes.index(b.label)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def from_yolo(line: str, width: int, height: int, classes: list[str]) -> Box:
    c, cx, cy, w, h = line.split()
    cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
    return Box(classes[int(c)], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
