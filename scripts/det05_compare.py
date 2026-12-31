"""Local pipe between the independent judge and two disposable Chromium processes."""
from __future__ import annotations

import base64
import json
import os
import signal
import subprocess

import numpy as np
import torch

from det05_assets import FEATURES, OUTPUTS, ROOT, encode
from det05_metrics import (GOAL, OUT, PLAN, audit_step, check, compare_detections, compare_named, compare_step,
                           fp32, progress, quality, quality_passed)
from det05_portable import KIT, check_kit, compare_environments, cpu_outputs, verify_export
from det05_reference import EVAL, KEYS, RUN, TRAIN, coverage, forward, persist_step, targets


def tensor(item, shape):
    check(item["shape"] == list(shape), "Unexpected browser shape")
    data = base64.b64decode(item["fp32"], validate=True)
    return fp32(np.frombuffer(data, dtype="<f4").copy().reshape(shape), shape)


def tensors(items, shapes):
    check(set(items) == set(shapes), "Browser tensor names")
    return {k: tensor(items[k], shape) for k, shape in shapes.items()}


RAW = {n: OUTPUTS[n][1:] for n in ("logits", "boxes")}
PRED = {**RAW, "corners": [300, 132]}
FIXED = {n: OUTPUTS[n][1:] for n in FEATURES}


class Browser:
    def __init__(self, report, fresh=False):
        self.mode = "fresh" if fresh else "train"
        self.report = report

    def __enter__(self):
        self.log = (RUN / f"{self.mode}.log").open("x")
        self.proc = subprocess.Popen(["node", "scripts/det05_browser.mjs", "--" + self.mode],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True,
                                     cwd=ROOT, start_new_session=True)
        try:
            check(self.receive() == {"ready": True}, "Browser startup")
        except BaseException:
            self.close()
            raise
        return self

    def receive(self):
        line = self.proc.stdout.readline()
        check(line, f"Browser stopped during {self.mode}, see local diagnostic")
        return json.loads(line)

    def call(self, action, *args):
        self.proc.stdin.write(encode({"action": action, "args": args}) + "\n")
        self.proc.stdin.flush()
        return self.receive()["result"]

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        finally:
            if self.proc.poll() is None:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
            self.proc.stdout.close()
            self.log.close()

    def __exit__(self, kind, value, tb):
        self.close()
        record = RUN / f"{self.mode}-network.json"
        if record.exists():
            network = json.loads(record.read_text())
            passed = not network["violations"] and sorted(network["requests"]) == sorted(network["served"])
            self.report[self.mode + "Network"] = {"get": len(network["served"]), "matched": passed}
            check(passed, "Unexpected browser communication")
        if not kind:
            check(record.exists() and self.proc.returncode == 0, "Incomplete network or browser evidence")


def read_step(raw, shapes, step, i):
    check(raw["step"] == step and raw["image"] == i, "Wrong step")
    check(set(raw["losses"]) == {"vfl", "l1", "giou", "total"}, "Loss keys")
    item = {"matches": raw["matches"], "prediction": tensors(raw["prediction"], PRED),
            "losses": {k: fp32(np.array(v, dtype="<f4"), ()) for k, v in raw["losses"].items()},
            "gradients": tensors(raw["gradients"], shapes), "updated": tensors(raw["updated"], shapes),
            "after": tensors(raw["after"], PRED)}
    if not PLAN["positiveSlots"][i]:
        item["directBoxGradient"] = tensor(raw["directBoxGradient"], RAW["boxes"])
    return item


class Paired:
    def __init__(self, native, report):
        self.native = native
        self.shapes = {n: native.initial[n].shape for n in KEYS}
        self.report = report
        self.record = report["browser"] = dict(steps=[], controls={}, comparison=[], samples={})
        self.features = {}
        self.outputs = [{}, {}]
        self.detections = {}

    def inspect(self, browser, images, final):
        losses = []
        for i in images:
            sample = browser.call("inspect", i, final)
            features = tensors(sample["features"], FIXED)
            result = tensors(sample["raw"], RAW)
            self.outputs[int(final)][i] = result
            report = self.record["samples"].setdefault(i, {})
            summary = compare_named(result, self.native.outputs[int(final)][i], OUT)
            key = "final" if final else "initial"
            report[key] = summary
            report[key + "Post"] = compare_detections(sample["detections"], result)
            if not final:
                self.features[i] = features
                report["features"] = compare_named(features, self.native.samples[i], OUT)
                report["initialCoverage"] = coverage(torch.from_numpy(result["boxes"]), targets(i)["boxes"])
            else:
                check(all(self.features[i][n].tobytes() == arr.tobytes() for n, arr in features.items()),
                      "Browser features changed")
                self.detections[i] = sample["detections"]
            np.savez(RUN / f"browser-{key}-{i}.npz", **features, **result)
            if i in TRAIN:
                losses.append(float(sample["loss"]))
        return losses

    def train(self, browser, checkpoint):
        initial = tensors(browser.call("initialize", self.report["recipe"]), self.shapes)
        check(all(v.tobytes() == self.native.initial[n].tobytes() for n, v in initial.items()),
              "Different initial tensors")
        current = initial
        before = self.inspect(browser, TRAIN, False)
        self.record["perImage0"] = before
        checkpoint("browser baseline")
        for step in range(len(PLAN["order"]) + 1):
            if step in PLAN["control"]["steps"]:
                i = PLAN["control"]["image"]
                # Check the very same FP32 values as the browser. This proposal
                # is recorded separately and cannot advance either trajectory.
                expected = forward(self.features[i], {**self.native.initial, **current}, self.native.config, i, True)
                observed = read_step(browser.call("update", i, True), self.shapes, step, i)
                persist_step(RUN / f"control-browser-{step}.npz", observed)
                persist_step(RUN / f"control-native-{step}.npz", expected)
                control = compare_step(observed, expected)
                control["assignments"] = {"native": expected["matches"], "browser": observed["matches"]}
                self.record["controls"][step] = control
                checkpoint(f"same-feature control {step}")
                check(control["passed"], f"Same-feature control {step} failed")
            if step == len(PLAN["order"]):
                break
            i = PLAN["order"][step]
            item = read_step(browser.call("update", i, False), self.shapes, step, i)
            persist_step(RUN / f"browser-step-{step + 1}.npz", item)
            audit = audit_step(item, current, not PLAN["positiveSlots"][i])
            self.record["steps"].append({"image": i, **audit})
            self.record["comparison"].append(compare_step(item, self.native.steps[step]))
            current = item["updated"]
            checkpoint(f"browser update {step + 1}")
        after = self.inspect(browser, TRAIN, True)
        self.record["progress"] = progress(initial, current, before, after)
        self.record["frozen"] = True
        check(self.record["progress"]["passed"], "Browser training gate")
        self.weights = current

    def evaluate(self, browser):
        check(len(self.record["steps"]) == 16, "Browser training incomplete")
        self.native.evaluate(self.report["native"])
        for final in (False, True):
            self.inspect(browser, EVAL, final)
        truth = {i: targets(i)["boxes"].numpy() for i in EVAL}
        metrics = {}
        for name, outputs in [("native", self.native.outputs), ("browser", self.outputs)]:
            before, after = [quality(out, truth) for out in outputs]
            metrics[name] = {"initial": before, "final": after, "passed": quality_passed(before, after)}
        self.report["quality"] = metrics
        comparison = self.record["comparison"]
        self.report["paired"] = {
            "stepComponents": all(row["passed"] for row in comparison),
            "lossGap": all(max(row["relativeLossGap"].values()) <= GOAL["maxOwnLossGap"] for row in comparison),
            "features": all(not v["outside"] for row in self.record["samples"].values() for v in row["features"].values()),
            "raw": all(not v["outside"] for row in self.record["samples"].values()
                       for k in ("initial", "final") for v in row[k].values()),
            "post": all(row["initialPost"] and row["finalPost"] for row in self.record["samples"].values()),
            "apGap": all(abs(metrics["native"][k]["ap50"] - metrics["browser"][k]["ap50"]) <= GOAL["maxAPGap"]
                         for k in ("initial", "final")),
            "detection": all(row["passed"] for row in metrics.values())}

    def execute(self, checkpoint):
        with Browser(self.report) as browser:
            self.train(browser, checkpoint)
            checkpoint("both paths trained")
            # The last composite verdict uses both the held-out set and all
            # three pairs of exported outputs. Never select a new checkpoint.
            self.evaluate(browser)
            checkpoint("held-out comparison")
            KIT.mkdir()
            download = browser.call("exportModel")
        # The training process and its browser profile must be gone before either reload.
        recipe = self.native.recipe
        self.report["export"] = verify_export(self.weights, recipe, download)
        checkpoint("validated standalone ONNX")
        with Browser(self.report, fresh=True) as browser:
            rows = browser.call("reload", download["sha256"], [recipe["files"][f"{i}.f32"] for i in range(8)])
            check(len(rows) == 8, "Fresh browser count")
            fresh = {i: tensors(row["raw"], RAW) for i, row in enumerate(rows)}
            fresh_detections = {i: row["detections"] for i, row in enumerate(rows)}
        checkpoint("fresh Chromium")
        cpu, cpu_detections = cpu_outputs()
        comparisons = compare_environments({"browser": self.outputs[1], "fresh": fresh, "cpu": cpu},
                                           {"browser": self.detections, "fresh": fresh_detections, "cpu": cpu_detections})
        self.report["reload"] = comparisons
        checkpoint("CPU and all three pairs")
        self.report["kit"] = check_kit(cpu, comparisons)
        self.report["paired"]["portable"] = all(row["passed"] for row in comparisons.values())
        return all(self.report["paired"].values())
