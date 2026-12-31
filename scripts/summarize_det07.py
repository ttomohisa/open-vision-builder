"""Check only saved arrays and compress DET-07, including any early stop. Never loads a model."""
import csv
import hashlib
import json

import numpy as np

from det05_metrics import OUT, audit_step, compare_named, stats
from det06_metrics import image_metrics, summarize
from det07_audit import compare_previous, fp_groups, hash_array, update_totals, weight_evidence
from det07_plan import ASSETS, EVAL, ORDER, REGISTRATION, RUN, STEM, TRAIN, count, digest, read, require, sha
from summarize_det06 import condensed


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
                    if ids == TRAIN:
                        matches = result["images"][str(i)]["matches"]
                        weighting, flags = weight_evidence(i, raw, matches, saved, rows[i]["detections"])
                        rows[i].update(matches=matches, weighting=weighting, fpWeighting=flags)
                    require(digest(rows[i]) == digest(result["images"][str(i)]), "Image metrics")
            summary = summarize(ids, rows, record[section]["initial"] if phase == "final" else None)
            require(all(v == result[k] for k, v in summary.items()), "Split metrics")
            if ids == TRAIN:
                require(fp_groups(rows) == result["fpWeighting"], "FP protection counts")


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


def verify_steps(name, steps, names):
    """Recheck the real FP32 update, weights and hashes, without a forward or a backward pass."""
    if not steps:
        return
    head = read(ASSETS / "head.json")["weights"]
    current = {k: np.asarray(head[k]["data"], dtype="<f4").reshape(head[k]["shape"]) for k in names}
    for number, row in enumerate(steps, 1):
        i = row["image"]
        item = {"matches": row["matches"]}
        with np.load(RUN / f"{name}-step-{number}.npz", allow_pickle=False) as saved:
            for key in saved.files:
                if "/" in key:
                    group, field = key.split("/")
                    item.setdefault(group, {})[field] = saved[key]
                else:
                    item[key] = saved[key]
        require(row["previous"] == fingerprint(current) and row["updated"] == fingerprint(item["updated"])
                and row["beforeHashes"] == {k: hash_array(v) for k, v in current.items()}
                and row["afterHashes"] == {k: hash_array(v) for k, v in item["updated"].items()}, "Step hash")
        proposal = {g: {k: hash_array(v) for k, v in item[g].items()}
                    for g in ("prediction", "losses", "gradients", "updated", "after")}
        require(digest(proposal) == row["proposal"], "Proposal hash")
        audit = audit_step(item, current, count(i) == 0)
        require(stats(item["directBoxGradient"]) == row["directBox"], "Direct box gradient")
        require(all(v == row[k] for k, v in audit.items()), "Step evidence")
        check, _ = weight_evidence(i, item["prediction"], row["matches"], item["weights"])
        require(check == row["weighting"], "Weight attribution")
        current = item["updated"]


def table(report, names, path):
    fields = ("unassigned", "protected", "partial", "full", "increased", "extraWeight", "extraVfl",
              "baseSha256", "appliedSha256")
    hashes = [(j, k) for j in range(8) for k in ("beforeHashes", "afterHashes")]
    terms = ("vfl", "l1", "giou", "total")
    columns = [(j, group, k) for j in range(8) for group in ("gradients", "deltas")
               for k in ("l2", "maxAbsolute", "nonzero")]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["path", "step", "image", "queries", "targets", *terms,
                         "directBoxGradientZero", "logitsChanged", "boxesChanged", "frozen",
                         "previous", "proposal", "updated", "sgdExact", *fields,
                         "directBox.l2", "directBox.maxAbsolute", "directBox.nonzero",
                         *[f"{j}.{g}.{k}" for j, g, k in columns], *[f"{j}.{k}" for j, k in hashes]])
        for name in ("native", "browser"):
            if name not in report:
                continue
            record = report[name]
            steps = record.pop("steps", [])
            record["stepCount"] = len(steps)
            verify_steps(name, steps, names)
            if "weighting" in record:
                require(update_totals(steps) == record["weighting"], "Weight totals")
            for number, row in enumerate(steps, 1):
                require(row["image"] == ORDER[number-1], "Order")
                if number > 1:
                    require(row["previous"] == steps[number-2]["updated"], "Trajectory hash")
                writer.writerow([name, number, row["image"],
                                 *[" ".join(map(str, row["matches"][k])) for k in ("predictionIndices", "targetIndices")],
                                 *[row["losses"][k] for k in terms], row["directBoxGradientZero"],
                                 row["changed"]["logits"], row["changed"]["boxes"], row.get("frozen"),
                                 row["previous"], row["proposal"], row["updated"], row["sgdExact"],
                                 *[row["weighting"][k] for k in fields],
                                 *[row["directBox"][k] for k in ("l2", "maxAbsolute", "nonzero")],
                                 *[row[g][names[j]][k] for j, g, k in columns],
                                 *[row[k][names[j]] for j, k in hashes]])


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
    report["vsDet06"] = compare_previous(report["native"].get("train", {}))
    for name in ("browser", "paired", "ownPath", "criteria", "export", "reload", "kit", "trainNetwork", "freshNetwork"):
        report.setdefault(name, None)
    for path_name in ("native", "browser"):
        if report[path_name] is not None:
            report[path_name].setdefault("evaluation", None)
    report["timeline"] = [s for s in report["timeline"] if "update" not in s[0]]
    report.update(localStatusSha256=sha(status), stepsSha256=sha(path))
    out = RUN / (STEM + ".json")
    out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(report["outcome"], report["stop"], "summary", sha(out), "steps", sha(path))


if __name__ == "__main__":
    main()
