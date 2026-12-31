"""Independent browser trajectory. Only same-feature controls share browser inputs."""
import json
import os
import signal
import subprocess

import numpy as np

from det05_compare import FIXED, PRED, RAW, tensor, tensors
from det05_metrics import OUT, compare_detections, compare_named, compare_step, fp32
from det05_reference import persist_step
from det06_metrics import GOAL, image_metrics, progress, summarize
from det06_plan import (ALL, CONTROLS, EVAL, ORDER, ROOT, RUN, TRAIN, count, encode, evaluation_passed,
                        read, record_gate, require)
from det06_portable import KIT, check_kit, compare_export, cpu_outputs, verify_graph
from det06_reference import KEYS, audit, fingerprint, proposal_digest, step


class Browser:
    def __init__(self, report, fresh=False):
        self.mode = "fresh" if fresh else "train"
        self.report = report

    def __enter__(self):
        self.log = (RUN / (self.mode + ".log")).open("x")
        self.process = subprocess.Popen(["node", "scripts/det06_browser.mjs", "--"+self.mode],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                        cwd=ROOT, text=True, start_new_session=True)
        try:
            require(self.receive() == {"ready": True}, "Chromium startup")
        except BaseException:
            self.close(True)
            raise
        return self

    def receive(self):
        line = self.process.stdout.readline()
        require(line, "Unexpected Chromium exit during " + self.mode)
        return json.loads(line)

    def call(self, action, *args):
        self.process.stdin.write(encode({"action": action, "args": args}) + "\n")
        self.process.stdin.flush()
        return self.receive()["result"]

    def close(self, abort):
        proc = self.process
        try:
            proc.stdin.close()
            if not abort:
                proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            proc.stdout.close()
            self.log.close()

    def __exit__(self, kind, value, tb):
        self.close(kind is not None and not issubclass(kind, ValueError))
        path = RUN / (self.mode + "-network.json")
        if path.exists():
            network = read(path)
            ok = not network["violations"] and sorted(network["served"]) == sorted(network["requests"])
            files = sorted(int(n[1:-4]) for n in network["served"] if n.endswith(".f32"))
            self.report[self.mode+"Network"] = {"get": len(network["served"]), "matched": ok,
                                                "images": files, "evaluationOpen": network["evaluationOpen"]}
            require(ok, "Unexpected traffic")
            if kind is None:
                expected = ALL if self.mode == "fresh" or self.report["gates"]["browserTrain"] else TRAIN
                require(files == expected, "Missing or repeated feature inputs")
        if kind is None:
            require(path.exists() and self.process.returncode == 0, "Network evidence or browser exit")


def decode(data, shapes, previous, i):
    require(data["step"] == previous and data["image"] == i, "Browser order")
    item = {"matches": data["matches"], "prediction": tensors(data["prediction"], PRED),
            "gradients": tensors(data["gradients"], shapes), "updated": tensors(data["updated"], shapes),
            "losses": {k: fp32(np.array(v, dtype="<f4"), ()) for k, v in data["losses"].items()},
            "after": tensors(data["after"], PRED)}
    if count(i) == 0:
        item["directBoxGradient"] = tensor(data["directBoxGradient"], RAW["boxes"])
    return item


class Paired:
    def __init__(self, reference, report, checkpoint):
        self.ref, self.report, self.checkpoint = reference, report, checkpoint
        self.shapes = {n: reference.initial[n].shape for n in KEYS}
        self.record = report["browser"] = dict(steps=[], controls=[], comparison=[], samples={}, train={})
        self.features, self.final, self.detections = {}, {}, {}

    def measure(self, driver, ids, phase):
        section = self.record["train" if ids == TRAIN else "evaluation"]
        rows, losses = {}, []
        for i in ids:
            data = driver.call("inspect", i, phase == "final")
            x, raw = tensors(data["features"], FIXED), tensors(data["raw"], RAW)
            linear = tensor(data["linear"], RAW["logits"])
            summary = self.record["samples"].setdefault(i, {})
            summary[phase] = compare_named(raw, self.ref.outputs[phase][i], OUT)
            summary[phase+"Post"] = compare_detections(data["detections"], raw)
            summary[phase+"Hash"] = fingerprint(raw)
            if phase == "initial":
                self.features[i] = x
                summary["features"] = compare_named(x, self.ref.features[i], OUT)
                summary["featureHash"] = fingerprint(x)
            else:
                require(fingerprint(x) == summary["featureHash"], "Feature mutation")
                self.final[i] = raw
                self.detections[i] = data["detections"]
            rows[i] = image_metrics(i, raw, linear)
            if ids == TRAIN:
                require(np.isfinite(data["loss"]), "Browser loss")
                losses.append(float(data["loss"]))
            np.savez(RUN / f"browser-{phase}-{i}.npz", **x, **raw, linear=linear)
        section[phase] = {**summarize(ids, rows, section.get("initial")), "images": rows}
        if ids == TRAIN:
            section[phase]["losses"] = losses

    def control(self, driver, current, n, i):
        # Current browser features and weights go to the reference head. No
        # assignments or teacher-generated updates ever go to the browser.
        ref = step(self.features[i], {**self.ref.initial, **current}, self.ref.config, i)
        actual = decode(driver.call("update", i, True), self.shapes, n, i)
        comparison = compare_step(actual, ref)
        comparison.update(step=n, image=i, assignments=[ref["matches"], actual["matches"]],
                          weights=fingerprint(current), features=fingerprint(self.features[i]),
                          nativeHash=proposal_digest(ref), browserHash=proposal_digest(actual))
        self.record["controls"].append(comparison)
        for name, proposal in (("native", ref), ("browser", actual)):
            persist_step(RUN / f"control-{name}-{n}-{i}.npz", proposal)
            audit(proposal, current, i)
        self.checkpoint(f"same-feature control {n}/{i}")
        require(comparison["passed"], f"Same-feature control {n}/{i} failed")

    def train(self, driver):
        initial = tensors(driver.call("initialize", self.report["recipe"]), self.shapes)
        require(all(v.tobytes() == self.ref.initial[n].tobytes() for n, v in initial.items()), "Initial weights")
        current = initial
        self.measure(driver, TRAIN, "initial")
        self.checkpoint("browser baseline")
        for n in range(len(ORDER)+1):
            for when, image in CONTROLS:
                if n == when:
                    self.control(driver, current, n, image)
            if n == len(ORDER):
                break
            i = ORDER[n]
            item = decode(driver.call("update", i, False), self.shapes, n, i)
            persist_step(RUN / f"browser-step-{n+1}.npz", item)
            # A browser update returns only after the complete cache and LQE byte checks.
            self.record["steps"].append({**audit(item, current, i), "frozen": True})
            self.record["comparison"].append(compare_step(item, self.ref.steps[n]))
            current = item["updated"]
            self.checkpoint(f"browser update {n+1}")
        require([(r["step"], r["image"]) for r in self.record["controls"]] == CONTROLS, "Missing controls")
        self.measure(driver, TRAIN, "final")
        self.record["frozen"] = True
        self.weights = current
        train = self.record["train"]
        self.record["progress"] = progress(initial, current, train["initial"]["losses"], train["final"]["losses"])
        return self.record["progress"]["passed"] and train["final"]["meetsCounts"]

    def compare_paths(self):
        steps, samples = self.record["comparison"], self.record["samples"]
        return {
            "stepComponents": len(steps) == len(ORDER) and all(row["passed"] for row in steps),
            "lossGap": all(max(row["relativeLossGap"].values()) <= GOAL["maxOwnLossGap"] for row in steps),
            "features": all(not t["outside"] for r in samples.values() for t in r["features"].values()),
            "raw": all(not t["outside"] for r in samples.values() for k in ("initial", "final") for t in r[k].values()),
            "post": all(r["initialPost"] and r["finalPost"] for r in samples.values()),
            "controls": len(self.record["controls"]) == 6 and all(r["passed"] for r in self.record["controls"]),
        }

    def execute(self):
        with Browser(self.report) as driver:
            trained = self.train(driver)
            self.report["paired"] = self.compare_paths()
            record_gate(self.report, "browserTrain", trained)
            self.checkpoint("browser training verdict")
            if not trained:
                return
            require(driver.call("openEvaluation") is True, "Holdout locked")
            self.ref.evaluate()
            self.record["evaluation"] = {}
            for phase in ("initial", "final"):
                self.measure(driver, EVAL, phase)
            self.report["paired"] = self.compare_paths()
            verdict = evaluation_passed({k: self.report[k]["evaluation"] for k in ("native", "browser")})
            self.report["criteria"] = verdict
            record_gate(self.report, "evaluation", all(verdict.values()))
            self.checkpoint("held-out verdict")
            if not self.report["gates"]["evaluation"]:
                return
            KIT.mkdir()
            download = driver.call("exportModel")
        # Training browser closed. Entire model and 48 images only.
        recipe = self.ref.recipe
        self.report["export"] = verify_graph(self.weights, recipe, download)
        self.checkpoint("verified complete graph")
        with Browser(self.report, fresh=True) as fresh:
            outputs = fresh.call("reload", download["sha256"], [recipe["files"][f"{i}.f32"] for i in ALL])
            require(len(outputs) == len(ALL), "Fresh browser count")
            reloaded = {i: tensors(row["raw"], RAW) for i, row in enumerate(outputs)}
            reported = {i: row["detections"] for i, row in enumerate(outputs)}
        self.checkpoint("fresh Chromium")
        cpu, cpu_lists = cpu_outputs(recipe)
        comparisons = self.report["reload"] = compare_export(
            recipe, {"browser": self.final, "fresh": reloaded, "cpu": cpu},
            {"browser": self.detections, "fresh": reported, "cpu": cpu_lists})
        self.checkpoint("CPU and three pair comparisons")
        self.report["kit"] = check_kit(cpu, comparisons)
        record_gate(self.report, "portable", all(r["passed"] for r in comparisons.values())
                    and self.report["kit"]["passed"])
        self.checkpoint("isolated kit")
