"""Self-contained, offline DET-05 inference example, copied to the private kit."""
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np
import onnxruntime as ort


def sha(data):
    return hashlib.sha256(data).hexdigest()


def detections(logits, boxes, size, class_id):
    if (logits.shape != (300, 1) or boxes.shape != (300, 4) or
            any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (logits, boxes))):
        raise ValueError("Unexpected K=1 output")
    width, height = size
    result = []
    scores = []
    for v in logits[:, 0]:
        z = math.exp(-abs(float(v)))
        scores.append(1 / (1 + z) if v >= 0 else z / (1 + z))
    for q in sorted(range(300), key=lambda i: (-scores[i], i))[:100]:
        if scores[q] < 0.3:
            break
        x, y, w, h = map(float, boxes[q])
        result.append({"query": q, "classId": class_id, "score": scores[q], "xyxy": [
            (x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height]})
    return result


def main(paths):
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text())
    model = (root / "model.onnx").read_bytes()
    labels = json.loads((root / "labels.json").read_text())
    if sha(model) != manifest["model"] or labels != [{"id": "red-cross-tile", "name": "Red cross tile"}]:
        raise ValueError("Model or label mismatch")
    config = ort.SessionOptions()
    config.inter_op_num_threads = config.intra_op_num_threads = 1
    session = ort.InferenceSession(model, sess_options=config, providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta().custom_metadata_map
    if (meta["ovb.recipe"] != "dfine-nano-custom-k1-v1" or json.loads(meta["ovb.classIds"]) != [labels[0]["id"]]
            or [(v.name, v.shape, v.type) for v in session.get_inputs() + session.get_outputs()] != [
                ("images", [1, 3, 640, 640], "tensor(float)"), ("logits", [1, 300, 1], "tensor(float)"),
                ("boxes", [1, 300, 4], "tensor(float)")]):
        raise ValueError("Model interface or class order")
    preprocess = runpy.run_path(str(root / "preprocess.py"))["preprocess_image"]
    for path in paths:
        x, size = preprocess(Path(path))
        logits, boxes = session.run(["logits", "boxes"], {"images": x})
        print(json.dumps({"input": sha(x.tobytes()), "logits": sha(logits.tobytes()), "boxes": sha(boxes.tobytes()),
                          "detections": detections(logits[0], boxes[0], size, labels[0]["id"])}, allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1:])
