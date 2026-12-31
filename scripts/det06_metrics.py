"""Judgment on FP32 arrays, independent of either training runtime."""
from collections import Counter
import math

import numpy as np

from det05_metrics import fp32, groups_changed, stats
from det06_plan import EVAL, K1, TRAIN, annotations, count, gates, require

GOAL = K1["criteria"]


def as_pixels(boxes):
    b = fp32(boxes, (300, 4)).astype(np.float64)
    require((b[:, 2:] > 0).all(), "Invalid box dimensions")
    return np.concatenate((b[:, :2] - b[:, 2:]/2, b[:, :2] + b[:, 2:]/2), axis=1) * [320, 240, 320, 240]


def overlaps(pixels, regions):
    # Reference rectangles stay in original, unclipped, half-open pixel coordinates.
    r = np.asarray([v["xyxy"] for v in regions], dtype=np.float64).reshape(-1, 4)
    a = pixels[:, None]
    side = np.minimum(a[..., 2:], r[:, 2:]) - np.maximum(a[..., :2], r[:, :2])
    both = np.maximum(side, 0).prod(-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (r[:, 2:] - r[:, :2]).prod(-1) - both
    require((union > 0).all() and np.isfinite(union).all(), "Degenerate overlap")
    return both / union


def coverage(iou):
    """Maximum cardinality, not a count of per-target maxima with query reuse."""
    require(iou.ndim == 2 and iou.shape[1] <= 2 and np.isfinite(iou).all(), "Coverage matrix")
    eligible = iou >= GOAL["iou"]
    # With two targets one distinct query for each exists iff both have
    # candidates and their union contains at least two different queries.
    return {"pairs": min(int(eligible.any(0).sum()), int(eligible.any(1).sum())),
            "maxIoU": iou.max(axis=0, initial=0).tolist()}


def encoder_coverage(i, boxes):
    positives = [r for r in annotations(i)[1] if r["kind"] == "P"]
    return coverage(overlaps(as_pixels(boxes), positives))


def assign(order, matrix, regions):
    """Return the greedy, score-ordered disposition of every detection."""
    available = [j for j, r in enumerate(regions) if r["kind"] == "P"]
    used = []
    for q in order:
        row = matrix[q]
        best = max(available, key=row.__getitem__, default=None)  # first (left) on ties
        if best is not None and row[best] >= GOAL["iou"]:
            available.remove(best)
            used.append(best)
            yield "TP"
        elif any(row[j] >= GOAL["iou"] for j in used):
            yield "duplicate"
        else:
            yield next((region["kind"] for j, region in enumerate(regions)
                        if region["kind"] != "P" and row[j] >= GOAL["iou"]), "background")


def image_metrics(i, raw, linear):
    """Measure ALL candidates before thresholds; only score the declared top 100."""
    regions = annotations(i)[1]
    matrix = overlaps(as_pixels(raw["boxes"]), regions)
    logits = fp32(raw["logits"], (300, 1))[:, 0].astype(np.float64)
    linear = fp32(linear, (300, 1))[:, 0].astype(np.float64)
    scores = np.exp(-np.logaddexp(0, -logits))
    order = np.argsort(-scores, kind="stable").tolist()
    top = order[:GOAL["top"]]

    def peak(q):
        # Effective additive correction, including the final FP32 addition's rounding.
        return dict(query=q, rank=order.index(q)+1, score=float(scores[q]), logit=float(logits[q]),
                    linear=float(linear[q]), lqeAdded=float(logits[q]-linear[q]))

    marked = []
    for j, region in enumerate(regions):
        best = next((q for q in order if matrix[q, j] >= GOAL["iou"]), None)
        marked.append(dict(kind=region["kind"], maxIoU=float(matrix[:, j].max()),
                           peak=peak(best) if best is not None else None))
    positives = [j for j, r in enumerate(regions) if r["kind"] == "P"]
    before = coverage(matrix[:, positives])
    above = [q for q in top if scores[q] >= GOAL["score"]]
    decisions = list(assign(above, matrix, regions))
    counts = Counter(decisions)
    result = dict(tp=counts["TP"], fp=len(above)-counts["TP"], fn=len(positives)-counts["TP"],
                  confusers=counts["B"]+counts["T"], fpKinds={k: counts[k] for k in ("duplicate", "B", "T", "background")},
                  peak=peak(order[0]), regions=marked, detections=list(zip(above, decisions)), **before)
    if i in EVAL:
        candidates = [q for q in top if scores[q] >= GOAL["apScore"]]
        result["apCandidates"] = [[q, float(scores[q]), flag == "TP"]
                                  for q, flag in zip(candidates, assign(candidates, matrix, regions), strict=True)]
    return result


def ap50(rows, total):
    # Same scores within an image use query number. Across images use image number first.
    ranked = sorted((-score, i, q, hit) for i, r in rows.items() for q, score, hit in r["apCandidates"])
    require(total > 0 and all(math.isfinite(r[0]) for r in ranked), "Invalid AP input")
    hits = np.cumsum([int(r[-1]) for r in ranked])
    precision = hits / np.arange(1, len(hits)+1)
    # Use integer comparisons at the exact recall boundaries (0, 1/100, ..., 1).
    n = GOAL["recallPoints"] - 1
    return float(np.mean([precision[hits*n >= k*total].max(initial=0) for k in range(n+1)]))


def summarize(ids, rows, baseline=None):
    total = gates(ids, rows, baseline)
    if ids == EVAL:
        total["ap50"] = ap50(rows, total["objects"])
    return total


def progress(initial, final, before, after):
    require(initial.keys() == final.keys() and len(initial) == 8 and len(before) == len(after) == len(TRAIN)
            and np.isfinite([before, after]).all(), "Invalid training history")
    deltas = {k: stats(fp32(final[k], v.shape)-v) for k, v in initial.items()}
    l0, l128 = map(lambda seq: float(np.mean(seq, dtype=np.float64)), (before, after))
    require(l0 > 0, "Non-positive initial loss")
    improvement = (l0-l128)/l0
    return dict(perImage0=before, perImage128=after, L0=l0, L128=l128, reduction=improvement, finalDelta=deltas,
                passed=groups_changed(deltas) and improvement >= GOAL["minTrainLossReduction"])


def check_assignment(i, matches):
    q = matches["predictionIndices"]
    require(sorted(matches["targetIndices"]) == list(range(count(i))) and len(set(q)) == len(q) == count(i)
            and all(type(j) is int and 0 <= j < 300 for j in q), "Invalid one-to-one training assignment")
