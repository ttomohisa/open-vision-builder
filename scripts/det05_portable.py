"""Independent verification of a single browser-produced ONNX and local kit."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx

import det05_kit
import prepare_detector as d
from det05_assets import ASSETS, ROOT, SOURCE, encode, session, write
from det05_metrics import OUT, PLAN, check, compare_detections, compare_named, fp32, match
from det05_reference import EVAL, KEYS, RUN, read_input, targets
from verify_detector import require_embedded_tensors

KIT = RUN / "kit"
MODEL = KIT / "model.onnx"


def verify_export(weights, recipe, download):
    check(d.sha256_file(MODEL) == download["sha256"] and MODEL.stat().st_size == download["bytes"], "Download")
    source = onnx.load(ASSETS / "complete.onnx", load_external_data=False)
    exported = onnx.load(MODEL, load_external_data=False)
    require_embedded_tensors(exported)
    onnx.checker.check_model(exported, full_check=True)
    d.tensor_inventory(exported)
    metadata = {"ovb.classIds": encode(PLAN["classIds"]), "ovb.recipe": PLAN["id"],
                "ovb.trainedParameters": encode(KEYS)}
    check(len(exported.metadata_props) == 3 and {p.key: p.value for p in exported.metadata_props} == metadata,
          "Export metadata")
    check(not exported.training_info and not exported.functions and len(exported.graph.output) == 2, "Extra graph")
    bindings = {name: p["parameter"] for p in recipe["parameters"] for name in p["initializers"]}
    check(set(bindings.values()) == set(weights) == set(KEYS), "Incomplete mapping")
    seen = set()
    originals = {item.name: item for item in source.graph.initializer}
    for item in exported.graph.initializer:
        if item.name in bindings:
            check(item.name not in seen, "Duplicate mapped initializer")
            seen.add(item.name)
            expected = weights[bindings[item.name]]
            check(fp32(onnx.numpy_helper.to_array(item), expected.shape).tobytes() == expected.tobytes(), item.name)
            item.CopyFrom(originals[item.name])
    # Undo exactly the allowed edits in memory and compare all other fields,
    # including node attributes, static dimensions, opsets and fixed initializers.
    exported.ClearField("metadata_props")
    check(seen == bindings.keys() and exported == source, "Unintended graph or fixed initializer change")
    return {**download, "bindings": len(seen), "fixedInitializers": len(originals) - len(seen),
            "unchangedNodes": len(source.graph.node), "embedded": True, "checker": True,
            "parameters": {n: d.tensor_sha256(v) for n, v in weights.items()}}


def cpu_outputs():
    model = session(MODEL, ["logits", "boxes"])
    results, detections = {}, {}
    for i in range(8):
        logits, boxes = model.run(["logits", "boxes"], {"images": read_input(i)})
        results[i] = {"logits": fp32(logits, (1, 300, 1))[0], "boxes": fp32(boxes, (1, 300, 4))[0]}
        detections[i] = det05_kit.detections(logits[0], boxes[0], (320, 240), PLAN["classIds"][0])
    return results, detections


def compare_environments(outputs, reported):
    comparisons = {}
    for i in range(8):
        arrays = {path + "-" + name: t for path, rows in outputs.items() for name, t in rows[i].items()}
        np.savez(RUN / f"raw-{i}.npz", **arrays)
        pairs = {left + "/" + right: compare_named(outputs[right][i], outputs[left][i], OUT)
                 for left, right in [("browser", "fresh"), ("browser", "cpu"), ("fresh", "cpu")]}
        baseline = reported["browser"][i]
        truth = targets(i)["boxes"].numpy()
        counts = {k: match(rows[i], truth)[0] for k, rows in reported.items()}
        post = {k: compare_detections(rows[i], outputs[k][i]) and compare_detections(rows[i], outputs["browser"][i])
                and compare_detections(baseline, outputs[k][i]) and counts[k] == counts["browser"]
                for k, rows in reported.items()}
        comparisons[i] = {"raw": pairs, "detections": post, "counts": counts,
                          "input": d.tensor_sha256(read_input(i)),
                          "output": {k: d.tensor_sha256(v) for k, v in arrays.items()},
                          "passed": all(post.values()) and not any(
                              v["outside"] for pair in pairs.values() for v in pair.values())}
    return comparisons


def check_kit(cpu, comparisons):
    for name in ["D_FINE_README.md", "LICENSE.txt", "MODEL_CARD.md", "TRANSFORMERS_LICENSE.txt"]:
        shutil.copyfile(SOURCE / name, KIT / name)
    shutil.copyfile(ROOT / "scripts/det05_kit.py", KIT / "predict.py")
    shutil.copyfile(ROOT / "public/kit/detect.py", KIT / "preprocess.py")  # only preprocess_image is imported
    write(KIT / "labels.json", [{"id": PLAN["classIds"][0], "name": "Red cross tile"}])
    write(KIT / "manifest.json", {
        "id": PLAN["id"], "model": d.sha256_file(MODEL), "checkpoint": PLAN["checkpoint"],
        "classIds": PLAN["classIds"], "releaseReady": False, "detectorQualification": "FAIL",
        "rawAndPostprocessingPassed": all(row["passed"] for row in comparisons.values())})
    (KIT / "NOTICE.txt").write_text(
        f"Research only. {d.MODEL_ID} at {d.SOURCE_REVISION}, COCO-only, Apache-2.0.\n"
        f"D-FINE {d.DFINE_COMMIT}. Transformers {d.TRANSFORMERS_COMMIT}.\n"
        "modeling_d_fine.py copyright 2025 Baidu Inc and The HuggingFace Inc. team.\n"
        "Changed to a one-class final projection. Updated it and final box MLP in Chromium on synthetic data.\n"
        "Exported embedded FP32 ONNX opset 17, with fixed 640x640 input. No real-world accuracy claim.\n")
    (KIT / "README.txt").write_text(
        "Private DET-05 fixture. Python 3.12, numpy 2.2.3, Pillow 11.1.0, onnxruntime 1.20.1 CPU.\n"
        "python -I predict.py image.png\n"
        "EXIF transpose, composite on white, half-pixel stretch to 640 square, RGB/255 NCHW.\n"
        "Sigmoid, top 100 at score >=0.3, xyxy in original oriented pixels. No NMS or clipping.\n"
        "Only predict.py is an entry point. preprocess.py provides the shared image reader.\n")
    # No repository on sys.path, no conversion step and no project files in the working directory.
    with tempfile.TemporaryDirectory() as tmp:
        isolated = shutil.copytree(KIT, Path(tmp) / "kit")
        trace = RUN / "kit-network.txt"
        command = ["strace", "-f", "-e", "trace=network", "-o", str(trace), sys.executable, "-I", "predict.py"]
        proc = subprocess.run(command + [str(ASSETS / f"{i}.png") for i in EVAL], cwd=isolated, check=True,
                              text=True, capture_output=True, timeout=90)
        check(all("exited with 0" in line for line in trace.read_text().splitlines()), "Kit network or signal")
        for i, line in zip(EVAL, proc.stdout.splitlines(), strict=True):
            item = json.loads(line)
            check(item["input"] == d.tensor_sha256(read_input(i))
                  and all(item[n] == d.tensor_sha256(v) for n, v in cpu[i].items())
                  and compare_detections(item["detections"], cpu[i]), "Independent offline kit output")
    return {"images": EVAL, "networkCalls": 0, "passed": True}
