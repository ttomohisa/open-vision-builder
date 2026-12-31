"""Only reached after both of the held-out detection gates and AP pass."""
from importlib.metadata import distribution
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

import det05_assets as k1
from det05_kit import detections
from det05_metrics import OUT, compare_detections, compare_named, fp32
import det05_portable as verifier
from det06_portable import PAIRS, counts
from det07_plan import ALL, ASSETS, EVAL, ID, K1, ROOT, RUN, require, sha, write
import prepare_detector as d

KIT = RUN / "kit"
MODEL = KIT / "model.onnx"


def verify_graph(weights, recipe, download):
    # Reuse the K=1 protobuf equality, embedded-data, parameter and checker
    # validations, without invoking the old eight-image comparison or its kit.
    paths = verifier.ASSETS, verifier.MODEL
    try:
        verifier.ASSETS, verifier.MODEL = ASSETS, MODEL
        return verifier.verify_export(weights, recipe, download)
    finally:
        verifier.ASSETS, verifier.MODEL = paths


def cpu_outputs(recipe):
    session = k1.session(MODEL, ["logits", "boxes"])
    results, reported = {}, {}
    for i in ALL:
        x = fp32(np.fromfile(ASSETS / f"{i}.f32", dtype="<f4").reshape(k1.INPUT), k1.INPUT)
        require(d.tensor_sha256(x) == recipe["files"][f"{i}.f32"], "CPU input")
        logits, boxes = session.run(["logits", "boxes"], {"images": x})
        results[i] = {"logits": fp32(logits, (1, 300, 1))[0], "boxes": fp32(boxes, (1, 300, 4))[0]}
        reported[i] = detections(logits[0], boxes[0], (320, 240), K1["classIds"][0])
    return results, reported


def compare_export(recipe, raw, lists):
    result = {}
    for i in ALL:
        arrays = {path+"-"+k: v for path, rows in raw.items() for k, v in rows[i].items()}
        np.savez(RUN / f"raw-{i}.npz", **arrays)
        amounts = {k: counts(i, v[i]) for k, v in lists.items()}
        own = {k: compare_detections(v[i], raw[k][i]) for k, v in lists.items()}
        pairs = {}
        for left, right in PAIRS:
            comparison = compare_named(raw[right][i], raw[left][i], OUT)
            forward = compare_detections(lists[right][i], raw[left][i])
            reverse = compare_detections(lists[left][i], raw[right][i])
            post = own[left] and own[right] and amounts[left] == amounts[right] and forward and reverse
            pairs[left+"/"+right] = {"raw": comparison, "post": post, "rightVsLeftRaw": forward,
                                    "leftVsRightRaw": reverse,
                                    "passed": post and all(not t["outside"] for t in comparison.values())}
        result[i] = dict(pairs=pairs, counts=amounts, ownPost=own, input=recipe["files"][f"{i}.f32"],
                         outputs={k: d.tensor_sha256(v) for k, v in arrays.items()},
                         queries={k: [v["query"] for v in rows[i]] for k, rows in lists.items()},
                         passed=all(p["passed"] for p in pairs.values()))
    return result


def dependency_notices():
    # These packages are installed separately for CPU inference. Do not bundle their binaries.
    notices = {}
    for name in ("numpy", "Pillow", "onnxruntime"):
        dist = distribution(name)
        for p in dist.files:
            if ".dist-info/LICENSE" in str(p) or str(p) in ("onnxruntime/LICENSE", "onnxruntime/ThirdPartyNotices.txt"):
                notices[f"{name}-{dist.version}-{p.name}"] = Path(p.locate())
    require(len(notices) == 4 and all(p.stat().st_size > 0 for p in notices.values()), "Dependency notices")
    return notices


def check_kit(cpu, comparisons):
    for name, source in dependency_notices().items():
        shutil.copyfile(source, KIT / name)
        require(sha(KIT / name) == sha(source), "Missing Python dependency notice")
    for name in ("D_FINE_README.md", "LICENSE.txt", "MODEL_CARD.md", "TRANSFORMERS_LICENSE.txt"):
        shutil.copyfile(k1.SOURCE / name, KIT / name)
    shutil.copyfile(ROOT / "scripts/det05_kit.py", KIT / "predict.py")  # independent K=1 CLI
    shutil.copyfile(ROOT / "public/kit/detect.py", KIT / "preprocess.py")
    write(KIT / "labels.json", [{"id": K1["classIds"][0], "name": "Red cross tile"}])
    write(KIT / "manifest.json", {"id": K1["id"], "experiment": ID, "model": sha(MODEL),
                                 "checkpoint": K1["checkpoint"], "classIds": K1["classIds"],
                                 "source": d.MODEL_ID, "revision": d.SOURCE_REVISION, "opset": 17,
                                 "images": [1, 3, 640, 640], "logits": [1, 300, 1], "boxes": [1, 300, 4],
                                 "provider": "CPUExecutionProvider", "precision": "float32",
                                 "releaseReady": False, "detectorQualification": "FAIL",
                                 "rawAndPostprocessingPassed": all(r["passed"] for r in comparisons.values())})
    (KIT / "NOTICE.txt").write_text(
        f"Private verification only. {d.MODEL_ID} at {d.SOURCE_REVISION}, COCO-only, Apache-2.0.\n"
        f"D-FINE {d.DFINE_COMMIT}. Transformers {d.TRANSFORMERS_COMMIT}.\n"
        "modeling_d_fine.py copyright 2025 Baidu Inc and The HuggingFace Inc. team.\n"
        "Replaced the final classification projection. Trained it and the final pretrained box MLP in Chromium.\n"
        "Synthetic tiles only. Exported a single embedded FP32 ONNX opset 17. No real-world quality claim.\n")
    (KIT / "README.txt").write_text(
        "DET-07 K=1 private verification. Python 3.12, numpy 2.2.3, Pillow 11.1.0, onnxruntime 1.20.1 CPU.\n"
        "python -I predict.py image.png\n"
        "EXIF transpose, composite on white, half-pixel stretch to 640 square, RGB/255 NCHW.\n"
        "Sigmoid, top 100 at score >= 0.30, xyxy in oriented pixels. No clipping or NMS.\n"
        "Only predict.py is an entry point. preprocess.py supplies the image reader.\n"
        "The model takes images and returns logits and normalized cxcywh boxes. See manifest.json for shapes.\n"
        "Provision requirements.txt separately. Use a local directory on your own host. No server is required.\n"
        "Keep the supplied attribution and license notices. This validation kit is not approved for publication.\n")
    write(KIT / "verification.json", comparisons)
    (KIT / "requirements.txt").write_text("numpy==2.2.3\nPillow==11.1.0\nonnxruntime==1.20.1\n")
    for name in ("D_FINE_README.md", "LICENSE.txt", "MODEL_CARD.md", "TRANSFORMERS_LICENSE.txt"):
        require(sha(KIT / name) == d.DOCUMENTS[name][1], "Kit provenance")
    require(sha(KIT / "predict.py") == sha(ROOT / "scripts/det05_kit.py")
            and sha(KIT / "preprocess.py") == sha(ROOT / "public/kit/detect.py"), "Kit code")
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        cwd = shutil.copytree(KIT, Path(tmp) / "kit")
        trace = RUN / "kit-network.txt"
        files = [str(ASSETS / f"{i}.png") for i in EVAL]
        command = ["strace", "-f", "-e", "trace=network", "-o", str(trace), sys.executable, "-I", "predict.py"]
        run = subprocess.run(command + files, cwd=cwd, check=True, text=True, capture_output=True, timeout=90)
        lines = trace.read_text().splitlines()
        require(lines and all("exited with 0" in line for line in lines), "Kit network or signal")
        for i, line in zip(EVAL, run.stdout.splitlines(), strict=True):
            item = json.loads(line)
            require(item["input"] == comparisons[i]["input"] and
                    all(item[k] == d.tensor_sha256(v) for k, v in cpu[i].items()) and
                    compare_detections(item["detections"], cpu[i]), "Offline PNG, outputs or detection order")
    return {"images": EVAL, "networkCalls": 0, "passed": True,
            "files": {p.name: sha(p) for p in KIT.iterdir()}}
