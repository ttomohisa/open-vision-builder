"""Model-free checks for DET-05. Compare raw tensors in their original order."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FIXTURES = Path(__file__).resolve().parents[1] / "tests/fixtures"
PLAN = json.loads((FIXTURES / "det05-plan.json").read_text())
LIMITS = json.loads((FIXTURES / "detector-training-tolerances.json").read_text())
GOAL = PLAN["criteria"]
OUT = PLAN["outputTolerance"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def fp32(x, shape=None):
    check(isinstance(x, np.ndarray) and x.dtype == "<f4" and (shape is None or x.shape == tuple(shape))
          and np.isfinite(x).all(), "Missing, non-finite, wrong shape or non-FP32 values")
    return x


def compare(actual, reference, tolerance):
    a = fp32(actual).astype(np.float64)
    r = fp32(reference, a.shape).astype(np.float64)
    delta = np.abs(a - r)
    absolute, relative = tolerance
    failed = delta > absolute + relative * np.abs(r)
    return {"outside": int(failed.sum()), "maxAbsolute": float(delta.max()),
            "firstFlatIndex": int(failed.argmax()) if failed.any() else None}


def compare_named(actual, reference, limits):
    check(actual.keys() == reference.keys() and actual, "Different or empty tensor sets")
    return {k: compare(actual[k], reference[k], limits[k]) for k in reference}


def compare_step(actual, reference):
    result = {"matches": actual["matches"] == reference["matches"]}
    for group, key in [("prediction", "Forward"), ("losses", "Loss"),
                       ("gradients", "Gradient"), ("updated", "SgdWeights")]:
        spec = LIMITS["pretrained" + key]
        limits = {n: (spec["absolute"], spec["relative"]) for n in reference[group]}
        result[group] = compare_named(actual[group], reference[group], limits)
    result["passed"] = result["matches"] and all(
        v["outside"] == 0 for k in ("prediction", "losses", "gradients", "updated") for v in result[k].values())
    result["relativeLossGap"] = {
        k: abs(float(actual["losses"][k]) - float(r)) / max(abs(float(r)), 1e-8)
        for k, r in reference["losses"].items()}
    return result


def stats(values):
    a = fp32(values).astype(np.float64)
    return {"l2": float(np.linalg.norm(a)), "maxAbsolute": float(np.abs(a).max()),
            "nonzero": int(np.count_nonzero(a))}


def groups_changed(measurements):
    return all(any(n.endswith(".weight") and stem in n and s["nonzero"] > 0
                   for n, s in measurements.items()) for stem in (".bbox_embed.", ".class_embed."))


def audit_step(step, previous, empty):
    check(step["gradients"].keys() == step["updated"].keys() == previous.keys(), "Unexpected update keys")
    gradients = {n: stats(g) for n, g in step["gradients"].items()}
    deltas = {}
    for n, v in previous.items():
        rate = PLAN["optimizer"]["classification" if ".class_embed." in n else "localization"]
        expected = v - np.float32(rate) * fp32(step["gradients"][n], v.shape)
        actual = fp32(step["updated"][n], v.shape)
        check(actual.tobytes() == expected.tobytes(), "Unexpected FP32 SGD update " + n)
        deltas[n] = stats(actual - v)
    losses = {k: float(fp32(v, ())) for k, v in step["losses"].items()}
    changed = {k: bool(np.any(fp32(step["after"][k], v.shape) != fp32(v)))
               for k, v in step["prediction"].items() if k in ("logits", "boxes")}
    if empty:
        check(step["matches"] == {"predictionIndices": [], "targetIndices": []}
              and losses["vfl"] > 0 and losses["l1"] == losses["giou"] == 0
              and stats(fp32(step["directBoxGradient"], (300, 4)))["nonzero"] == 0, "Negative example")
    else:
        check(groups_changed(gradients) and groups_changed(deltas) and changed == {"logits": True, "boxes": True},
              "Missing positive weight gradient, FP32 delta or forward change")
    return dict(matches=step["matches"], losses=losses, gradients=gradients, deltas=deltas,
                changed=changed, directBoxGradientZero=True if empty else None)


def progress(initial, final, before, after):
    deltas = {k: stats(fp32(final[k], v.shape) - fp32(v)) for k, v in initial.items()}
    check(len(before) == len(after) == 4 and np.isfinite([before, after]).all(), "Training losses")
    a, b = float(np.mean(before)), float(np.mean(after))
    check(a > 0, "Non-positive baseline")
    reduction = (a - b) / a
    return {"perImage0": before, "perImage16": after, "L0": a, "L16": b, "reduction": reduction,
            "finalDelta": deltas, "passed": groups_changed(deltas) and reduction >= GOAL["minTrainLossReduction"]}


def corners(box):
    x, y, w, h = box
    return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])


def postprocess(raw, threshold):
    logits = fp32(raw["logits"], (300, 1))[:, 0].astype(np.float64)
    boxes = fp32(raw["boxes"], (300, 4)).astype(np.float64)
    scores = np.exp(-np.logaddexp(0, -logits))
    return [{"query": int(q), "classId": PLAN["classIds"][0], "score": float(scores[q]),
             "xyxy": (corners(boxes[q]) * [320, 240, 320, 240]).tolist()}
            for q in np.argsort(-scores, kind="stable")[:GOAL["top"]] if scores[q] >= threshold]


def compare_detections(reported, raw):
    expected = postprocess(raw, GOAL["score"])
    if len(reported) != len(expected):
        return False
    for actual, target in zip(reported, expected, strict=True):
        if any(actual[k] != target[k] for k in ("query", "classId")):
            return False
        q = target["query"]
        delta = {k: a + r * np.abs(raw[k][q].astype(np.float64)) for k, (a, r) in OUT.items() if k in raw}
        cx, cy, w, h = delta["boxes"]
        bounds = [delta["logits"][0] / 4, *([320 * (cx + w / 2), 240 * (cy + h / 2)] * 2)]
        coords = lambda item: np.asarray([item["score"], *item["xyxy"]], dtype=np.float64)
        check(coords(actual).shape == (5,) and np.isfinite(coords(actual)).all(), "Invalid detection")
        if (np.abs(coords(actual) - coords(target)) > bounds).any():
            return False
    return True


def iou(a, b):
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return overlap / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - overlap)


def match(detections, targets):
    remaining = {j: corners(box.astype(np.float64)) * [320, 240, 320, 240] for j, box in enumerate(targets)}
    flags = []
    for item in detections:
        scores = {n: iou(np.asarray(item["xyxy"]), box) for n, box in remaining.items()}
        best = max(scores, key=scores.get) if scores else None
        hit = best is not None and scores[best] >= GOAL["iou"]
        if hit:
            del remaining[best]
        flags.append((item["score"], bool(hit)))
    tp = sum(hit for _, hit in flags)
    return {"tp": tp, "fp": len(flags) - tp, "fn": len(remaining)}, flags


def quality(outputs, targets):
    counts, ranked = {}, []
    for i in PLAN["evaluation"]:
        counts[i], _ = match(postprocess(outputs[i], GOAL["score"]), targets[i])
        _, flags = match(postprocess(outputs[i], GOAL["apScore"]), targets[i])
        ranked.extend(flags)
    total = {k: sum(c[k] for c in counts.values()) for k in ("tp", "fp", "fn")}
    check(total["tp"] + total["fn"] == 4, "Expected four holdout objects")
    hits = np.cumsum([hit for _, hit in sorted(ranked, key=lambda p: -p[0])])
    precision = hits / np.arange(1, len(hits) + 1)
    ap = np.mean([precision[hits / 4 >= r].max(initial=0) for r in np.linspace(0, 1, GOAL["recallPoints"])])
    return {**total, "perImage": counts, "ap50": float(ap)}


def quality_passed(before, after):
    return (after["tp"] >= GOAL["minTruePositives"] and after["fp"] <= GOAL["maxFalsePositives"]
            and after["fn"] <= GOAL["maxFalseNegatives"] and after["perImage"][5]["tp"] == 2
            and after["perImage"][7]["fp"] == 0 and after["fp"] + after["fn"] < before["fp"] + before["fn"]
            and before["ap50"] - after["ap50"] <= GOAL["maxAPDrop"])
