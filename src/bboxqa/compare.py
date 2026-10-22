"""Compare two annotators' boxes on one image using greedy IoU matching."""
from __future__ import annotations

from .boxes import Box, iou


def match(a: list[Box], b: list[Box], thr: float = 0.5):
    """Greedy one-to-one matching by descending IoU. Returns (pairs, only_a, only_b)."""
    cands = sorted(((iou(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b)), reverse=True)
    used_a, used_b, pairs = set(), set(), []
    for s, i, j in cands:
        if s < thr:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j); pairs.append((i, j, s))
    only_a = [i for i in range(len(a)) if i not in used_a]
    only_b = [j for j in range(len(b)) if j not in used_b]
    return pairs, only_a, only_b


def agreement(a: list[Box], b: list[Box], thr: float = 0.5) -> dict:
    """Box-level F1 (location) and label agreement among matched boxes."""
    pairs, oa, ob = match(a, b, thr)
    tp = len(pairs)
    denom = 2 * tp + len(oa) + len(ob)
    f1 = 2 * tp / denom if denom else 1.0
    same = sum(a[i].label == b[j].label for i, j, _ in pairs)
    return {
        "matched": tp, "missed_by_b": len(oa), "extra_in_b": len(ob), "f1": f1,
        "label_agreement": same / tp if tp else None,
        "mean_iou": sum(s for _, _, s in pairs) / tp if tp else None,
        "label_conflicts": [(i, j, a[i].label, b[j].label) for i, j, _ in pairs if a[i].label != b[j].label],
    }
