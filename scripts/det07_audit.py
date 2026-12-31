"""Inspect actual detached weight buffers and compare counts. No model or training calls."""
from collections import Counter
import hashlib
import math

import numpy as np

from det05_metrics import fp32
from det06_metrics import check_assignment
from det07_plan import ASSETS, BASELINE, ORDER, TRAIN, VARIANTS, read, require


def hash_array(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def inspect_weights(raw, truth, matches, weights, detections=()):
    """Independent vectorized check, keeping only the aggregate and FP dispositions."""
    z = fp32(raw["logits"], (300, 1))[:, 0].astype(np.float64)
    b = fp32(raw["boxes"], (300, 4)).astype(np.float64)
    n = len(truth)
    t = fp32(truth, (n, 4)).astype(np.float64)
    require(n <= 2 and np.all(b[:, 2:] > 0) and np.all(t[:, 2:] > 0), "Bad geometry")
    q = matches["predictionIndices"]
    require(len(q) == len(set(q)) == n and all(0 <= j < 300 for j in q)
            and sorted(matches["targetIndices"]) == list(range(n)), "Incomplete assignment")
    assigned = np.zeros(300, bool)
    assigned[q] = True
    p = np.array([1/(1+math.exp(-v)) if v >= 0 else math.exp(v)/(1+math.exp(v)) for v in z.tolist()])
    r = np.clip((p-.15)/.15, 0, 1)
    u = np.zeros(300)
    lo, hi = b[:, :2] - b[:, 2:]/2, b[:, :2] + b[:, 2:]/2
    for box in t:
        extent = np.minimum(hi, box[:2]+box[2:]/2) - np.maximum(lo, box[:2]-box[2:]/2)
        denominator = np.minimum(b[:, 2:].prod(1), box[2:].prod())
        u = np.maximum(u, np.clip(np.maximum(extent, 0).prod(1)/denominator, 0, 1))
    a = np.clip(1-2*u, 0, 1)
    active = ~assigned & (r > 0)
    masks = {"protected": active & (a == 0), "partial": active & (a > 0) & (a < 1),
             "full": active & (a == 1)}
    correction = .75 * r * a * p * (1-p)
    correction[assigned] = 0
    base, used = (fp32(weights[k], (300, 1))[:, 0] for k in ("base", "applied"))
    expected = base.copy()
    change = correction > 0
    expected[change] = base[change].astype(np.float64) + correction[change]
    require(expected.tobytes() == used.tobytes() and (base >= 0).all() and (used >= base).all(),
            "Applied FP32 VFL weights differ from the rule or a protected byte changed")
    # FP64 attribution of the actual FP32 delta at this prediction. All changed labels are zero.
    delta = used.astype(np.float64) - base
    impact = float(np.sum(delta * np.logaddexp(0, z)) / max(n, 1))
    stats = dict(unassigned=300-n, **{k: int(v.sum()) for k, v in masks.items()},
                 increased=int((delta > 0).sum()), extraWeight=float(delta.sum()), extraVfl=impact,
                 baseSha256=hash_array(base), appliedSha256=hash_array(used))
    flags = {**masks, "assigned": assigned}
    fp = {str(j): next(k for k, mask in flags.items() if mask[j]) for j, kind in detections if kind != "TP"}
    return stats, fp


def weight_evidence(i, raw, matches, weights, detections=()):
    require(i in TRAIN, "No evaluation loss")
    check_assignment(i, matches)
    truth = np.array(read(ASSETS / f"{i}.json")["targets"]["boxes"], dtype="<f4").reshape(-1, 4)
    return inspect_weights(raw, truth, matches, weights, detections)


def update_totals(steps):
    require([r["image"] for r in steps] == ORDER, "Missing or out-of-order updates")
    totals = {key: sum(row["weighting"][key] for row in steps)
              for key in ("unassigned", "protected", "partial", "full", "increased", "extraWeight", "extraVfl")}
    totals["updatesWithIncrease"] = sum(row["weighting"]["increased"] > 0 for row in steps)
    require(totals["increased"] > 0, "No FP32 increase in any real update")
    return totals


def fp_groups(rows):
    counts = Counter(flag for row in rows.values() for flag in row["fpWeighting"].values())
    require(sum(row["fp"] for row in rows.values()) == counts.total(), "Missing FP disposition")
    return {k: counts[k] for k in ("assigned", "protected", "partial", "full")}


def summarize_scene(images, ids):
    rows = [images[str(i)] for i in ids]
    sums = {key: sum(r[key] for r in rows) for key in ("tp", "fp", "fn", "pairs")}
    total = sums["tp"] + sums["fn"]
    kinds = {k: sum(r["fpKinds"][k] for r in rows) for k in ("B", "T", "duplicate", "background")}
    return {**sums, **kinds, "recall": sums["tp"]/total if total else None,
            "fpImages": sum(r["fp"] > 0 for r in rows),
            "both": sum(r["tp"] == 2 for r in rows) if any(i % 4 == 0 for i in ids) else None}


def compare_previous(train):
    """Use only the closed DET-06 aggregate. No DET-06 arrays, model or execution."""
    previous = read(BASELINE)["native"]["train"]
    sections = {"all": TRAIN, **{variant: TRAIN[j::4] for j, variant in enumerate(VARIANTS)}}
    result = {}
    for phase in ("initial", "final"):
        if phase not in train:
            result[phase] = None
            continue
        old, new = previous[phase]["images"], train[phase]["images"]
        def pair(ids):
            return {"det06": summarize_scene(old, ids), "det07": summarize_scene(new, ids)}
        result[phase] = dict(scenes={k: pair(ids) for k, ids in sections.items()},
                             images={i: pair([i]) for i in TRAIN},
                             newMisses=[i for i in TRAIN if new[str(i)]["fn"] > old[str(i)]["fn"]])
    return result
