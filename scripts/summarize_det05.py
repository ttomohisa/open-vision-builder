"""Aggregate the single recorded DET-05 run without model loading or inference."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from det05_metrics import OUT, check, compare_named

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/det05/run"
REGISTRATION = ROOT / "docs/verification/2026-12-31-det05-registration.json"
STEM = "2026-12-31-det05"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def steps(report, names, path):
    """One row per group of eight tensors, ordered as in the registration."""
    terms = ["vfl", "l1", "giou", "total"]
    metrics = ["l2", "maxAbsolute", "nonzero"]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["path", "step", "image", "queries", "targets", *terms, "directBoxGradientZero",
                         *[f"{j}.{group}.{k}" for j in range(8) for group in ("gradients", "deltas") for k in metrics]])
        for source in ["native", "browser"]:
            for i, row in enumerate(report[source]["steps"], 1):
                match = row["matches"]
                check(sorted(row["changed"]) == ["boxes", "logits"], "Missing next forward")
                if match["predictionIndices"]:
                    check(all(row["changed"].values()), "Positive forward unchanged")
                writer.writerow([source, i, row["image"],
                                 *[" ".join(map(str, match[k])) for k in ("predictionIndices", "targetIndices")],
                                 *[row["losses"][k] for k in terms], row["directBoxGradientZero"],
                                 *[row[group][name][k] for name in names for group in ("gradients", "deltas")
                                   for k in metrics]])


def summarize():
    status = RUN / "status.json"
    report = json.loads(status.read_text())
    reg = json.loads(REGISTRATION.read_text())["fingerprint"]
    check(report["stage"] == "all planned comparisons" and report["recipe"] == reg["recipe"], "Incomplete evidence")
    out = {k: report[k] for k in ("reservation", "recipe", "startedAt", "finishedAt", "elapsedSeconds",
                                  "attempts", "retries", "stop", "outcome", "releaseReady", "detectorQualification",
                                  "paired", "quality", "export", "trainNetwork", "freshNetwork", "kit")}
    table = RUN / (STEM + "-steps.csv")
    steps(report, [r["parameter"] for r in reg["parameters"]], table)
    out.update(implementation=reg["implementation"], registrationSha256=sha(REGISTRATION),
               localStatusSha256=sha(status), stepsSha256=sha(table),
               milestones=[s for s in report["timeline"] if "update" not in s[0]],
               identicalCandidatesFeaturesBoxes=report["native"]["identicalCandidatesFeaturesBoxes"])
    for source in ["native", "browser"]:
        block = report[source]
        out[source] = {"frozen": block["frozen"], "progress": block["progress"]}
    browser = report["browser"]
    out["controls"] = {}
    for step, row in browser["controls"].items():
        out["controls"][step] = {"passed": row["passed"], "matches": row["matches"],
                                 "maxAbs": {k: max(v["maxAbsolute"] for v in row[k].values())
                                            for k in ("prediction", "losses", "gradients", "updated")}}
    out["ownPath"] = {}
    for k in ("prediction", "losses", "gradients", "updated"):
        items = [row[k] for row in browser["comparison"]]
        out["ownPath"][k] = {
            "outsideByStep": [sum(v["outside"] for v in row.values()) for row in items],
            "outsideByTensor": {n: sum(row[n]["outside"] for row in items) for n in items[0]},
            "maxAbsolute": max(v["maxAbsolute"] for row in items for v in row.values())}
    out["ownPath"]["matched"] = sum(row["matches"] for row in browser["comparison"])
    out["ownPath"]["maximumRelativeLossGap"] = max(
        ({"gap": x, "step": i, "term": term} for i, row in enumerate(browser["comparison"], 1)
         for term, x in row["relativeLossGap"].items()), key=lambda a: a["gap"])
    out["ownPath"]["firstUpdate"] = browser["comparison"][0]["prediction"]
    out["samples"] = {}
    for i, row in report["reload"].items():
        b = browser["samples"][i]
        check(row["input"] == reg["assets"][f"{i}.f32"], "Input")
        with np.load(RUN / f"raw-{i}.npz") as arrays:
            check(row["output"] == {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()},
                  "Original output digest")
            raw = {p: {n: arrays[p + "-" + n] for n in ("logits", "boxes")} for p in ("browser", "fresh", "cpu")}
            for pair, values in row["raw"].items():
                left, right = pair.split("/")
                check(values == compare_named(raw[right], raw[left], OUT), "Pair summary")
            peaks = {k: float(1 / (1 + np.exp(-values["logits"].astype(float).max()))) for k, values in raw.items()}
        out["samples"][i] = {
            **report["native"]["coverage"][i], "browserInitial": b["initialCoverage"],
            "outside": {k: {n: m["outside"] for n, m in b[k].items()} for k in ("features", "initial", "final")},
            "maxScore": peaks, "postprocessing": all(row["detections"].values()), "pairs": row["raw"]}
    out["firstTrainingImage"] = browser["samples"]["0"]["features"]
    (RUN / (STEM + ".json")).write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    summarize()
