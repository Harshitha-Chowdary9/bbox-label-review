"""Generate synthetic 'surface defect' images plus two noisy annotators, so the tool can be demoed
without real data. Images are drawn with PIL: grey metal-like texture with scratches and dents."""
from __future__ import annotations

import random

from PIL import Image, ImageDraw

from .boxes import Box

CLASSES = ["scratch", "dent"]


def make_image(seed: int, size=(320, 240)):
    rnd = random.Random(seed)
    img = Image.new("RGB", size, (150, 150, 155))
    d = ImageDraw.Draw(img)
    for _ in range(400):
        x, y = rnd.randrange(size[0]), rnd.randrange(size[1])
        g = rnd.randrange(135, 170)
        d.point((x, y), (g, g, g + 4))
    truth = []
    for _ in range(rnd.randint(1, 3)):
        w, h = rnd.randint(40, 90), rnd.randint(8, 16)
        x, y = rnd.randint(5, size[0] - w - 5), rnd.randint(5, size[1] - h - 5)
        d.line((x, y, x + w, y + h), fill=(70, 70, 75), width=2)
        truth.append(Box("scratch", x, y, x + w, y + h))
    for _ in range(rnd.randint(0, 2)):
        r = rnd.randint(12, 25)
        x, y = rnd.randint(r, size[0] - r), rnd.randint(r, size[1] - r)
        d.ellipse((x - r, y - r, x + r, y + r), outline=(95, 95, 100), width=3)
        truth.append(Box("dent", x - r, y - r, x + r, y + r))
    return img, truth


def noisy_annotator(truth: list[Box], seed: int, jitter=4, miss=0.1, flip=0.05) -> list[Box]:
    rnd = random.Random(seed)
    out = []
    for b in truth:
        if rnd.random() < miss:
            continue
        lab = b.label if rnd.random() > flip else rnd.choice(CLASSES)
        j = lambda: rnd.uniform(-jitter, jitter)
        out.append(Box(lab, b.x1 + j(), b.y1 + j(), b.x2 + j(), b.y2 + j()))
    return out
