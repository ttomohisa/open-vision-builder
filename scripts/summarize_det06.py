"""Check only saved arrays and compress DET-06, including any early stop. Never loads a model."""
import csv
import hashlib
import json

import numpy as np

from det05_metrics import OUT, compare_named
from det06_metrics import image_metrics, summarize
from det06_plan import (EVAL, ORDER, REGISTRATION, RUN, STEM, TRAIN, digest, read, require, sha)


def fingerprint(values):
    return digest({k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in values.items()})


def verify_images(name, record):
    for section, ids in (("train", TRAIN), ("evaluation", EVAL)):
        for phase in ("initial", "final"):
            if phase not in record.get(section, {}):
                continue
            result = record[section][phase]
            rows = {}
            for i in ids:
                with np.load(RUN / f"{name}-{phase}-{i}.npz", allow_pickle=False) as saved:
                    raw = {k: saved[k] for k in ("logits", "boxes")}
                    expected = (record["outputHashes"][phase][str(i)] if name == "native"
                                else record["samples"][str(i)][phase+"Hash"])
                    require(fingerprint(raw) == expected, "Raw output hash")
                    rows[i] = image_metrics(i, raw, saved["linear"])
                    require(digest(rows[i]) == digest(result["images"][str(i)]), "Image metrics")
            summary = summarize(ids, rows, record[section]["initial"] if phase == "final" else None)
            require(all(v == result[k] for k, v in summary.items()), "Split metrics")


def verify_exports(report, assets):
    for i, item in report.get("reload", {}).items():
        require(item["input"] == assets[f"{i}.f32"], "Export input")
        with np.load(RUN / f"raw-{i}.npz", allow_pickle=False) as values:
            require({k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in values.items()} == item["outputs"],
                    "Export outputs")
            for pair, row in item["pairs"].items():
                left, right = pair.split("/")
                reference = {k: values[left+"-"+k] for k in ("logits", "boxes")}
                actual = {k: values[right+"-"+k] for k in reference}
                require(compare_named(actual, reference, OUT) == row["raw"], "Export comparison")


def table(report, names, path):
    terms = ("vfl", "l1", "giou", "total")
    columns = [(j, group, k) for j in range(8) for group in ("gradients", "deltas")
               for k in ("l2", "maxAbsolute", "nonzero")]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["path", "step", "image", "queries", "targets", *terms,
                         "directBoxGradientZero", "logitsChanged", "boxesChanged", "frozen",
                         "previous", "proposal", "updated", *[f"{j}.{g}.{k}" for j, g, k in columns]])
        for name in ("native", "browser"):
            if name not in report:
                continue
            record = report[name]
            steps = record.pop("steps", [])
            record["stepCount"] = len(steps)
            for number, row in enumerate(steps, 1):
                require(row["image"] == ORDER[number-1], "Order")
                if number > 1:
                    require(row["previous"] == steps[number-2]["updated"], "Trajectory hash")
                writer.writerow([name, number, row["image"],
                                 *[" ".join(map(str, row["matches"][k])) for k in ("predictionIndices", "targetIndices")],
                                 *[row["losses"][k] for k in terms], row["directBoxGradientZero"],
                                 row["changed"]["logits"], row["changed"]["boxes"], row.get("frozen"),
                                 row["previous"], row["proposal"], row["updated"],
                                 *[row[g][names[j]][k] for j, g, k in columns]])


def condensed(comparisons):
    out = {"total": len(comparisons),
           "assignmentMismatches": [j+1 for j, r in enumerate(comparisons) if not r["matches"]],
           "relativeLossGaps": [r["relativeLossGap"] for r in comparisons]}
    for group in ("prediction", "losses", "gradients", "updated"):
        data = [entry[group] for entry in comparisons]
        out[group] = {
            "outsideByStep": [sum(v["outside"] for v in row.values()) for row in data],
            "tensors": {k: {
                "outside": sum(r[k]["outside"] for r in data),
                "maxAbsolute": max(r[k]["maxAbsolute"] for r in data),
                "first": next(([j+1, r[k]["firstFlatIndex"]] for j, r in enumerate(data) if r[k]["outside"]), None)
            } for k in data[0]},
        }
    return out


def main():
    status = RUN / "status.json"
    report = read(status)
    reg = read(REGISTRATION)["fingerprint"]
    require(report["outcome"] in ("STOPPED", "FAIL", "PASS") and report["recipe"] == reg["recipe"]
            and report["implementation"] == reg["implementation"]
            and report["registrationSha256"] == sha(REGISTRATION), "Record or registration mismatch")
    for name in ("native", "browser"):
        if name in report:
            verify_images(name, report[name])
    verify_exports(report, reg["assets"])
    path = RUN / (STEM + "-steps.csv")
    table(report, [p["parameter"] for p in reg["parameters"]], path)
    if "browser" in report:
        comparisons = report["browser"].pop("comparison", [])
        if comparisons:
            report["ownPath"] = condensed(comparisons)
    report["timeline"] = [s for s in report["timeline"] if "update" not in s[0]]
    report.update(localStatusSha256=sha(status), stepsSha256=sha(path))
    out = RUN / (STEM + ".json")
    out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    print(report["outcome"], report["stop"], "summary", sha(out), "steps", sha(path))


if __name__ == "__main__":
    main()
