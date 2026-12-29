#!/usr/bin/env python3
"""Run an Open Vision Builder classifier with NumPy, ONNX Runtime, and Pillow.

python predict.py --model model.onnx --verify-report report.json
python predict.py --model model.onnx --image image.png --labels labels.json
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SIZE = 224
INPUT_SHAPE = [1, 3, SIZE, SIZE]
ATOL, RTOL = 2e-4, 1e-4
# rgba-pattern-v1, the little-endian FP32 input recorded by prepare_model.py.
INPUT_SHA256 = "10137b9e98ddfa54fae3af344530b4169bcc391961fb95a550234ef6b01377c3"


def preprocess_image(path: Path, size: int = SIZE) -> np.ndarray:
    """Decode, apply EXIF orientation, float-composite on white, and resize."""
    with Image.open(path) as image:
        rgba = np.asarray(ImageOps.exif_transpose(image).convert("RGBA"), dtype=np.float64)
    height, width = rgba.shape[:2]
    if not isinstance(size, int) or size <= 0 or size > 2048:
        raise ValueError("Target size must be an integer between 1 and 2048")
    alpha = rgba[:, :, 3:4] / 255
    rgb = rgba[:, :, :3] * alpha + 255 * (1 - alpha)
    output = np.empty((1, 3, size, size), dtype=np.float32)
    for oy in range(size):
        sy = (oy + 0.5) * height / size - 0.5
        floor_y = math.floor(sy)
        fy = sy - floor_y
        y0, y1 = max(0, min(height - 1, floor_y)), max(0, min(height - 1, floor_y + 1))
        for ox in range(size):
            sx = (ox + 0.5) * width / size - 0.5
            floor_x = math.floor(sx)
            fx = sx - floor_x
            x0, x1 = max(0, min(width - 1, floor_x)), max(0, min(width - 1, floor_x + 1))
            for channel in range(3):
                top = rgb[y0, x0, channel] * (1 - fx) + rgb[y0, x1, channel] * fx
                bottom = rgb[y1, x0, channel] * (1 - fx) + rgb[y1, x1, channel] * fx
                value = top * (1 - fy) + bottom * fy
                output[0, channel, oy, ox] = (value / 255 - MEAN[channel]) / STD[channel]
    return output


def read_labels(labels_file: Path) -> list:
    labels = json.loads(labels_file.read_text(encoding="utf-8"))
    if not isinstance(labels, list) or not labels or any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("labels.json must contain a nonempty JSON array of class names")
    if len(set(labels)) != len(labels):
        raise ValueError("Class names must be unique")
    return labels


def cpu_session(model_bytes: bytes) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    # Loading bytes keeps this example independent of any checkpoint or external
    # weights beside the single complete model.onnx file supplied by the user.
    return ort.InferenceSession(model_bytes, sess_options=options, providers=["CPUExecutionProvider"])


def predict(model: Path, image: Path, labels_file: Path) -> dict:
    labels = read_labels(labels_file)
    session = cpu_session(model.read_bytes())
    inputs = session.get_inputs()
    if len(inputs) != 1 or inputs[0].shape != INPUT_SHAPE or inputs[0].type != "tensor(float)":
        raise ValueError("Expected one FP32 image input with shape [1,3,224,224]")
    outputs = session.get_outputs()
    output_name = "logits" if any(value.name == "logits" for value in outputs) else outputs[0].name if len(outputs) == 1 else None
    if output_name is None:
        raise ValueError("Expected a logits output for an Open Vision Builder classifier")
    values = session.run([output_name], {inputs[0].name: preprocess_image(image)})[0]
    if values.shape != (1, len(labels)) or not np.isfinite(values).all():
        raise ValueError("Logits must be finite and match the number of supplied class names")
    logits = values[0].astype(np.float64)
    exponential = np.exp(logits - logits.max())
    probabilities = exponential / exponential.sum()
    order = np.argsort(-probabilities)
    return {
        "predictedLabel": labels[int(order[0])],
        "labels": labels,
        "logits": logits.tolist(),
        "probabilities": probabilities.tolist(),
        "topPredictions": [
            {"label": labels[int(index)], "probability": float(probabilities[index])}
            for index in order[:5]
        ],
    }


def fixture_vector(path: Path, fixture: dict, key: str, count: int) -> np.ndarray:
    values = fixture.get(key)
    if (not isinstance(values, list) or len(values) != count
            or any(type(x) not in (int, float) for x in values)):
        raise ValueError(f"{path.name}: {key} must be a flat array of {count} numbers")
    try:
        with np.errstate(over="ignore"):
            array = np.asarray(values, dtype=np.float32)
    except OverflowError as error:
        raise ValueError(f"{path.name}: {key} exceeds FP32 range") from error
    if not np.isfinite(array).all():
        raise ValueError(f"{path.name}: {key} must contain only finite FP32 values")
    return array


def read_record(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as error:
        raise ValueError(f"{path.name}: invalid UTF-8 JSON") from error
    version = data.get("schemaVersion") if isinstance(data, dict) else None
    if type(version) is not int or version != 1:
        raise ValueError(f"{path.name}: expected schema version 1")
    return data


def has_shape(spec, shape: list) -> bool:
    # JSON true compares equal to 1 in Python, but is not a tensor dimension.
    return (isinstance(spec, dict) and spec.get("shape") == shape
            and all(type(dim) is int for dim in spec["shape"]))


def check_manifest(manifest: dict, report: dict, classes: int) -> None:
    if manifest.get("task") != "image-classification":
        raise ValueError("manifest.json: expected an image classifier")
    # These records describe the public checkpoint, not the exported model.
    if not isinstance(manifest.get("source"), dict) or manifest["source"] != report.get("model"):
        raise ValueError("manifest.json source differs from report.json model")
    image = manifest.get("input")
    if (not has_shape(image, INPUT_SHAPE) or image.get("name") != "images"
            or image.get("mean") != list(MEAN) or image.get("std") != list(STD)
            or image.get("resize") != "bilinear-half-pixel-stretch"
            or image.get("color") != "RGB" or image.get("alpha") != "composite-white-float"):
        raise ValueError("manifest.json: unexpected image input or preprocessing")
    output = manifest.get("output")
    if (not has_shape(output, [1, classes]) or output.get("name") != "logits"
            or output.get("labels") != "labels.json" or output.get("postprocess") != "softmax"):
        raise ValueError("manifest.json: expected one output logit per class in labels.json")


def run_reference(model: Path, model_bytes: bytes, labels: list, values: np.ndarray) -> np.ndarray:
    try:
        session = cpu_session(model_bytes)
    except Exception as error:
        raise ValueError(f"{model.name}: ONNX Runtime could not load the model") from error
    metadata = session.get_modelmeta().custom_metadata_map
    try:
        embedded = json.loads(metadata.get("ovb.labels", ""))
    except (ValueError, RecursionError) as error:
        raise ValueError(f"{model.name}: missing or invalid ovb.labels") from error
    if embedded != labels:
        raise ValueError(f"{model.name}: ovb.labels and labels.json differ in names or order")
    output_shape = [1, len(labels)]
    for ports, name, shape in [(session.get_inputs(), "images", INPUT_SHAPE),
                               (session.get_outputs(), "logits", output_shape)]:
        if (len(ports) != 1 or ports[0].name != name or ports[0].shape != shape
                or ports[0].type != "tensor(float)"):
            raise ValueError(f"{model.name}: expected one FP32 {name} tensor of shape {shape}")
    try:
        actual = session.run(["logits"], {"images": values.reshape(INPUT_SHAPE)})[0]
    except Exception as error:
        raise ValueError(f"{model.name}: ONNX Runtime could not run the reference input") from error
    if actual.dtype != np.float32 or list(actual.shape) != output_shape or not np.isfinite(actual).all():
        raise ValueError(f"{model.name}: expected finite FP32 logits of shape {output_shape}")
    return actual[0]


def verify(model: Path, report_path: Path) -> dict:
    # Only open known siblings of the report, never paths supplied by JSON.
    report = read_record(report_path)
    manifest = read_record(report_path.with_name("manifest.json"))
    try:
        labels = read_labels(report_path.with_name("labels.json"))
    except (ValueError, RecursionError) as error:
        raise ValueError(f"labels.json: invalid JSON class list ({error})") from error
    if not 2 <= len(labels) <= 8 or labels != report.get("labels"):
        raise ValueError(f"labels.json and {report_path.name} must have the same 2 to 8 labels in order")
    check_manifest(manifest, report, len(labels))

    model_bytes = model.read_bytes()
    digest = hashlib.sha256(model_bytes).hexdigest()
    for name, entry in [("manifest.json", manifest.get("model")), (report_path.name, report.get("artifact"))]:
        if not isinstance(entry, dict) or entry.get("file") != "model.onnx":
            raise ValueError(f"{name}: expected a model.onnx file entry")
        if entry.get("sha256") != digest:
            raise ValueError(f"{name}: SHA-256 does not match {model.name}")
    size = report["artifact"].get("bytes")
    if type(size) is not int or size != len(model_bytes):
        raise ValueError(f"{report_path.name}: size does not match {model.name}")

    fixture = report.get("parityFixture")
    if not has_shape(fixture, INPUT_SHAPE) or fixture.get("source") != "generated-public-rgba-pattern-v1":
        raise ValueError(f"{report_path.name}: unexpected parityFixture source or shape")
    values = fixture_vector(report_path, fixture, "input", math.prod(INPUT_SHAPE))
    if hashlib.sha256(values.astype("<f4", copy=False).tobytes()).hexdigest() != INPUT_SHA256:
        raise ValueError(f"{report_path.name}: input does not match the generated reference tensor")
    expected = fixture_vector(report_path, fixture, "expectedLogits", len(labels))
    actual = run_reference(model, model_bytes, labels, values)

    # Match scripts/predict.py. The report cannot set its own acceptance threshold.
    reference = expected.astype(np.float64)
    error = np.abs(actual.astype(np.float64) - reference)
    allowance = ATOL + RTOL * np.abs(reference)
    mismatched = int(np.count_nonzero(error > allowance))
    result = {
        "passed": mismatched == 0,
        "modelSha256": digest,
        "onnxruntimeVersion": ort.__version__,
        "tolerances": {"atol": ATOL, "rtol": RTOL},
        "comparison": {
            "values": len(labels),
            "maxAbsoluteError": float(error.max()),
            "maxToleranceRatio": float((error / allowance).max()),
            "mismatchedValues": mismatched,
        },
    }
    if mismatched:
        result["error"] = f"{model.name}: logits differ from {report_path.name} expectedLogits beyond tolerance"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", type=Path)
    mode.add_argument("--verify-report", type=Path, help="Check the bundled reference without an image")
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    if (args.image is None) != (args.labels is None):
        parser.error("use --image and --labels together, or --verify-report alone")
    try:
        if args.verify_report:
            result = verify(args.model, args.verify_report)
        else:
            result = predict(args.model, args.image, args.labels)
    except Exception as error:
        result = {"error": str(error)}
        if args.verify_report:
            result["passed"] = False
        print(json.dumps(result, ensure_ascii=False))
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 1 if args.verify_report and not result["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
