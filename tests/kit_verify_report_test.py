"""Offline failure cases for the portable kit. The browser test covers the real ZIP."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from onnx import TensorProto, helper, numpy_helper

from scripts.prepare_model import fixture_rgba, preprocess_rgba

ROOT = Path(__file__).resolve().parents[1]
SHAPE = [1, 3, 224, 224]
LABELS = ["one", "two"]


def classifier(logits=(0, -2), *, input_type=TensorProto.FLOAT, output_type=TensorProto.FLOAT,
               shape=SHAPE, labels=LABELS):
    # Constant logits let us vary a single expected value across a tolerance boundary.
    values = np.array([logits], dtype=helper.tensor_dtype_to_np_dtype(output_type))
    graph = helper.make_graph(
        [helper.make_node("Identity", ["values"], ["logits"])], "kit-test",
        [helper.make_tensor_value_info("images", input_type, shape)],
        [helper.make_tensor_value_info("logits", output_type, values.shape)],
        [numpy_helper.from_array(values, "values")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    helper.set_model_props(model, {"ovb.labels": json.dumps(labels)})
    return model.SerializeToString()


class KitVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pixels = preprocess_rgba(fixture_rgba(), 40, 32).flatten().tolist()

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="ovb-verify-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        shutil.copyfile(ROOT / "public/kit/predict.py", self.root / "predict.py")
        self.fixture = {"source": "generated-public-rgba-pattern-v1", "shape": SHAPE,
                        "input": self.pixels.copy(), "expectedLogits": [0, -2]}
        source = {"sha256": "a" * 64}
        self.report = {"schemaVersion": 1, "labels": LABELS, "parityFixture": self.fixture, "model": source}
        self.manifest = {
            "schemaVersion": 1, "task": "image-classification", "source": source,
            "input": {"name": "images", "shape": SHAPE, "color": "RGB", "alpha": "composite-white-float",
                      "resize": "bilinear-half-pixel-stretch", "mean": [0.485, 0.456, 0.406],
                      "std": [0.229, 0.224, 0.225]},
            "output": {"name": "logits", "shape": [1, 2], "postprocess": "softmax", "labels": "labels.json"},
        }
        self.write("labels.json", LABELS)
        self.set_model(classifier())

    def write(self, name, value):
        (self.root / name).write_text(json.dumps(value), encoding="utf-8")

    def set_model(self, data):
        (self.root / "model.onnx").write_bytes(data)
        model = {"file": "model.onnx", "sha256": hashlib.sha256(data).hexdigest()}
        self.manifest["model"] = model
        self.report["artifact"] = {**model, "bytes": len(data)}

    def check_cli(self, error=None):
        self.write("manifest.json", self.manifest)
        self.write("report.json", self.report)
        proc = subprocess.run([sys.executable, "-I", "predict.py", "--model", "model.onnx",
                               "--verify-report", "report.json"], cwd=self.root,
                              capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertLess(len(proc.stdout), 1024)
        self.assertEqual(proc.returncode, 0 if error is None else 1, proc.stdout or proc.stderr[:500])
        result = json.loads(proc.stdout)
        self.assertIs(result["passed"], error is None)
        if error:
            self.assertRegex(result["error"], error)
        return result

    def test_uses_fixed_tolerance_relative_to_reference(self):
        self.report["verification"] = {"atol": 1e6, "rtol": 1e6}
        self.fixture["expectedLogits"] = [0.00020001, -1.9997]
        result = self.check_cli()
        self.assertEqual(result["tolerances"], {"atol": 2e-4, "rtol": 1e-4})
        self.assertEqual(result["comparison"]["values"], 2)
        self.assertEqual(result["comparison"]["mismatchedValues"], 0)
        self.assertNotIn("logits", result)
        self.fixture["expectedLogits"][0] = 0.00020003
        failed = self.check_cli("report.json.*tolerance")
        self.assertEqual(failed["comparison"]["mismatchedValues"], 1)
        self.assertGreater(failed["comparison"]["maxToleranceRatio"], 1)

    def test_mixed_report_and_same_size_model(self):
        previous = self.report["artifact"]
        self.set_model(classifier((1, -2)))
        self.assertEqual(self.report["artifact"]["bytes"], previous["bytes"])
        self.report["artifact"] = previous
        self.check_cli("report.json.*SHA-256")
        (self.root / "model.onnx").write_bytes(classifier())
        self.check_cli("manifest.json.*SHA-256")

    def test_reordered_labels_even_when_both_json_files_agree(self):
        self.write("labels.json", LABELS[::-1])
        self.check_cli("labels.json.*report.json")
        self.report["labels"] = LABELS[::-1]
        self.check_cli("model.onnx.*ovb.labels")

    def test_malformed_manifest_and_report(self):
        for record, key, bad, reason in [
            (self.manifest, "schemaVersion", True, "manifest.json.*version"),
            (self.manifest, "source", {"sha256": "b" * 64}, "manifest.json.*report.json"),
            (self.manifest["input"], "shape", [True, 3, 224, 224], "manifest.json.*input"),
            (self.manifest["output"], "shape", [1, 3], "manifest.json.*output"),
            (self.fixture, "shape", [True, 3, 224, 224], "report.json.*shape"),
            (self.report["artifact"], "bytes", 0, "report.json.*size"),
        ]:
            with self.subTest(key=key, reason=reason), patch.dict(record, {key: bad}):
                self.check_cli(reason)

    def test_broken_input_and_nonfinite_reference(self):
        for value in [True, "0", float("nan"), 1e50, 0.0]:
            with self.subTest(value=value):
                self.fixture["input"][0] = value
                self.check_cli("report.json.*input")
        self.fixture["input"] = self.pixels
        for logits in [[0], [[0, -2]], [float("inf"), -2]]:
            with self.subTest(logits=logits):
                self.fixture["expectedLogits"] = logits
                self.check_cli("report.json.*expectedLogits")

    def test_rejects_incompatible_or_nonfinite_onnx_even_with_matching_hashes(self):
        for model, reason in [
            (classifier(shape=[1, 3, 112, 112]), "images"),
            (classifier(input_type=TensorProto.DOUBLE), "images"),
            (classifier((0, -2, 4)), "logits"),
            (classifier(output_type=TensorProto.DOUBLE), "logits"),
            (classifier((0, float("nan"))), "finite"),
        ]:
            with self.subTest(reason=reason):
                self.set_model(model)
                self.check_cli("model.onnx.*" + reason)

    def test_missing_and_malformed_labels(self):
        path = self.root / "labels.json"
        path.unlink()
        self.check_cli("labels.json")
        path.write_text("[", encoding="utf-8")
        self.check_cli("labels.json.*JSON")
        self.write("labels.json", ["same", "same"])
        self.check_cli("labels.json.*unique")
        self.write("labels.json", ["one"])
        self.check_cli("labels.json.*report.json")

    def test_image_and_verification_arguments_cannot_be_mixed(self):
        for option in ["--image", "--labels"]:
            with self.subTest(option=option):
                proc = subprocess.run([sys.executable, "-I", "predict.py", "--model", "model.onnx",
                                       "--verify-report", "report.json", option, "unused"],
                                      cwd=self.root, capture_output=True, text=True, timeout=30)
                self.assertEqual(proc.returncode, 2)
                self.assertIn(option, proc.stderr)
