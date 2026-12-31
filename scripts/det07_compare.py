"""Independent browser trajectory. Only same-feature controls share browser inputs."""
import subprocess

import numpy as np

from det05_compare import FIXED, RAW, tensor, tensors
from det05_metrics import OUT, compare_detections, compare_named, compare_step
from det06_compare import Browser as Pipe, Paired as PairedMetrics, decode as decode_step
from det06_metrics import image_metrics, progress, summarize
from det07_audit import fp_groups, update_totals, weight_evidence
from det07_plan import (ALL, CONTROLS, EVAL, ORDER, ROOT, RUN, TRAIN, evaluation_passed,
                        read, record_gate, require)
from det07_portable import KIT, check_kit, compare_export, cpu_outputs, verify_graph
from det07_reference import audit, fingerprint, persist_step, proposal_digest, step
from det07_trial import FailedCondition


class Browser(Pipe):
    def __enter__(self):
        self.log = (RUN / (self.mode + ".log")).open("x")
        self.process = subprocess.Popen(["node", "scripts/det07_browser.mjs", "--"+self.mode],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                        cwd=ROOT, text=True, start_new_session=True)
        try:
            require(self.receive() == {"ready": True}, "Chromium startup")
        except BaseException:
            self.close(True)
            raise
        return self

    def __exit__(self, kind, value, tb):
        self.close(kind is not None and not issubclass(kind, (ValueError, FailedCondition)))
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


def weights(data):
    return tensors(data["weights"], {"base": (300, 1), "applied": (300, 1)})


def decode(data, shapes, previous, i):
    decoded = decode_step(data, shapes, previous, i)
    if "directBoxGradient" not in decoded:
        decoded["directBoxGradient"] = tensor(data["directBoxGradient"], RAW["boxes"])
    return {**decoded, "weights": weights(data)}


class Paired(PairedMetrics):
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
            extra = {}
            if ids == TRAIN:
                extra = weights(data)
                weighting, flags = weight_evidence(i, raw, data["matches"], extra, rows[i]["detections"])
                rows[i].update(matches=data["matches"], weighting=weighting, fpWeighting=flags)
                require(np.isfinite(data["loss"]), "Browser loss")
                losses.append(float(data["loss"]))
            np.savez(RUN / f"browser-{phase}-{i}.npz", **x, **raw, linear=linear, **extra)
        section[phase] = {**summarize(ids, rows, section.get("initial")), "images": rows}
        if ids == TRAIN:
            section[phase].update(losses=losses, fpWeighting=fp_groups(rows))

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
            comparison[name+"Weighting"] = audit(proposal, current, i)["weighting"]
        self.checkpoint(f"same-feature control {n}/{i}")
        if not comparison["passed"]:
            raise FailedCondition(f"Same-feature control {n}/{i} failed")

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
        self.record["weighting"] = update_totals(self.record["steps"])
        self.measure(driver, TRAIN, "final")
        self.record["frozen"] = True
        self.weights = current
        train = self.record["train"]
        self.record["progress"] = progress(initial, current, train["initial"]["losses"], train["final"]["losses"])
        return self.record["progress"]["passed"] and train["final"]["meetsCounts"]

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
