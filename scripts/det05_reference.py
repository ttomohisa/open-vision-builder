"""The independent PyTorch-first gate and stateless controls for DET-05."""
from __future__ import annotations

import json

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import det05_assets as assets
import generate_detector_training_reference as ref
import prepare_detector as d
from det05_metrics import PLAN, OUT, audit_step, check, compare_named, fp32, progress

TRAIN = PLAN["train"]
EVAL = PLAN["evaluation"]
RUN = assets.STORE / "run"
KEYS = ref.TRAINABLE


def read_input(i):
    return fp32(np.fromfile(assets.ASSETS / f"{i}.f32", dtype="<f4").reshape(assets.INPUT), assets.INPUT)


def targets(i):
    item = json.loads((assets.ASSETS / f"{i}.json").read_text())
    example = item["targets"]
    n = len(PLAN["positiveSlots"][i])
    check(item["classIds"] == PLAN["classIds"] and item["review"] == ("complete" if n else "empty")
          and example["labels"] == [0] * n, "Class order, review or targets")
    return {"labels": torch.tensor(example["labels"], dtype=torch.long),
            "boxes": torch.tensor(example["boxes"], dtype=torch.float32).reshape(n, 4)}


def coverage(boxes, truth):
    check(tuple(boxes.shape) == (300, 4), "Expected all candidates")
    if not len(truth):
        return {"maxIoU": [], "pairs": 0}
    iou, _ = ref.ious(boxes, truth)
    eligible = fp32(iou.numpy(), (300, len(truth))) >= PLAN["criteria"]["iou"]
    rows, cols = linear_sum_assignment(eligible.astype(np.int32), maximize=True)
    return {"maxIoU": iou.amax(dim=0).tolist(), "pairs": int(eligible[rows, cols].sum())}


@torch.no_grad()
def capture(base, wrapper, i, original=False):
    # The public outer model hides enc_topk_* without labels. Tap the inner model
    # and verify reconstructed indices against both tensors actually gathered.
    captured = {}

    def proposals(_module, _args, output):
        scores = output.enc_outputs_class
        check(scores.ndim == 3 and scores.shape[-1] == 80, "Encoder must retain COCO")
        indices = scores.max(-1).values.topk(300, dim=1).indices
        top = scores.gather(1, indices.unsqueeze(-1).expand(-1, -1, 80))
        coords = output.enc_outputs_coord_logits.gather(1, indices.unsqueeze(-1).expand(-1, -1, 4)).sigmoid()
        check(torch.equal(top, output.enc_topk_logits) and torch.equal(coords, output.enc_topk_bboxes),
              "Encoder candidate indices")
        captured.update(indices=indices[0].numpy(), encoder=fp32(coords[0].numpy(), (300, 4)))

    hook = base.model.register_forward_hook(proposals)
    shapes = d.OUTPUT_SHAPES if original else assets.OUTPUTS
    try:
        out = wrapper(torch.from_numpy(read_input(i)))
        for (name, shape), v in zip(shapes.items(), out, strict=True):
            captured[name] = fp32(v.numpy(), shape)[0]
    finally:
        hook.remove()
    return captured


def numpy_values(values):
    return {n: fp32(t.detach().numpy()) for n, t in values.items()}


def trainables(weights):
    return {n: weights[n] for n in KEYS}


def forward(features, weights, config, i=None, update=False):
    # Only these eight leaves receive gradients. The source eval module never trains.
    params = {k: torch.from_numpy(v).requires_grad_(update and k in KEYS) for k, v in weights.items()}
    x = {k: torch.from_numpy(v) for k, v in features.items()}
    pred = ref.forward(x, params, config)
    result = {"prediction": numpy_values(pred)}
    if i is None:
        return result
    losses, matches = ref.loss_and_match(pred, targets(i))
    result.update(losses=numpy_values(losses), matches=matches)
    if not update:
        return result
    pred["boxes"].retain_grad()
    losses["total"].backward()
    gradients = {k: params[k].grad for k in KEYS}
    with torch.no_grad():
        updated = dict(params)
        for k in KEYS:
            rate = PLAN["optimizer"]["classification" if k in KEYS[-2:] else "localization"]
            updated[k] = params[k] - gradients[k] * rate
        after = ref.forward(x, updated, config)
    result.update(gradients=numpy_values(gradients), updated=numpy_values(trainables(updated)),
                  after=numpy_values(after), directBoxGradient=fp32(pred["boxes"].grad.numpy()))
    return result


def persist_step(path, step):
    np.savez(path, **{group + "/" + name: t for group in ("prediction", "gradients", "updated", "after")
                      for name, t in step[group].items()})


class Native:
    def __init__(self, recipe):
        self.recipe = recipe
        self.base, _, self.aliases = d.load_source_model(assets.SOURCE)
        self.samples, self.steps, self.outputs = {}, [], [{}, {}]

    def verify_frozen(self):
        check(assets.state_digest(self.base, self.aliases, KEYS) == self.recipe["frozenState"],
              "Frozen parameters or BN state changed")
        check(d.tensor_sha256(self.config["projection"]) == self.recipe["projection"], "Projection")
        check({k: d.tensor_sha256(self.weights[k]) for k in ref.FROZEN} == self.recipe["frozenLqe"], "LQE")
        check(assets.digest({str(i): {k: d.tensor_sha256(v) for k, v in self.samples[i].items()}
                             for i in TRAIN}) == self.training_hash, "Frozen prefix features changed")

    def prepare(self, report):
        source = d.export_wrapper(self.base)
        original = {i: capture(self.base, source, i, True) for i in TRAIN}
        config = assets.customize(self.base, self.aliases)
        self.wrapper = d.export_wrapper(self.base)
        self.config = {**config, "projection": torch.tensor(config["projection"], dtype=torch.float32)}
        self.initial = numpy_values({k: self.base.state_dict()[k].clone() for k in assets.PARAMS})
        self.weights = self.initial.copy()
        head = json.loads((assets.ASSETS / "head.json").read_text())
        check(config == head["config"] and self.initial.keys() == head["weights"].keys(), "Head config")
        for name, v in self.initial.items():
            saved = head["weights"][name]
            check(v.tobytes() == np.asarray(saved["data"], dtype="<f4").tobytes()
                  and list(v.shape) == saved["shape"], name)
        for i in TRAIN:
            sample = self.capture_custom(i, report)
            for n in ["indices", "encoder", "boxes", *assets.FEATURES]:
                check(sample[n].tobytes() == original[i][n].tobytes(), f"Replacement changed {i}/{n}")
        report["identicalCandidatesFeaturesBoxes"] = True
        self.training_hash = assets.digest({str(i): {k: d.tensor_sha256(v) for k, v in self.samples[i].items()}
                                            for i in TRAIN})
        self.verify_frozen()
        check(sum(report["coverage"][i]["initial"]["pairs"] for i in TRAIN) > 0, "No initial final-box match")

    def capture_custom(self, i, report):
        sample = capture(self.base, self.wrapper, i)
        np.savez(RUN / f"native-{i}.npz", **sample)
        truth = targets(i)["boxes"]
        report.setdefault("coverage", {})[i] = {
            "encoder": coverage(torch.from_numpy(sample["encoder"]), truth),
            "initial": coverage(torch.from_numpy(sample["boxes"]), truth)}
        self.samples[i] = {n: sample[n] for n in assets.FEATURES}
        initial = forward(self.samples[i], self.initial, self.config)["prediction"]
        self.outputs[0][i] = {k: initial[k] for k in ("logits", "boxes")}
        checks = compare_named(self.outputs[0][i], {k: sample[k] for k in ("logits", "boxes")}, OUT)
        check(not any(v["outside"] for v in checks.values()), "Native head differs from intact model")
        return sample

    def measure(self, images):
        losses = []
        for i in images:
            out = forward(self.samples[i], self.weights, self.config, i if i in TRAIN else None)
            if i in TRAIN:
                losses.append(float(out["losses"]["total"]))
            self.outputs[1][i] = {k: out["prediction"][k] for k in ("logits", "boxes")}
        return losses

    def train(self, report, checkpoint):
        before = self.measure(TRAIN)
        report.update(steps=[], perImage0=before)
        for step, i in enumerate(PLAN["order"], 1):
            item = forward(self.samples[i], self.weights, self.config, i, update=True)
            persist_step(RUN / f"native-step-{step}.npz", item)
            audit = audit_step(item, trainables(self.weights), not PLAN["positiveSlots"][i])
            self.steps.append(item)
            self.weights.update(item["updated"])
            report["steps"].append({"image": i, **audit})
            checkpoint(f"native update {step}")
        after = self.measure(TRAIN)
        self.verify_frozen()
        report["frozen"] = True
        report["progress"] = progress(trainables(self.initial), trainables(self.weights), before, after)
        check(report["progress"]["passed"], "Native training gate")

    def evaluate(self, report):
        check(len(self.steps) == 16, "Native training incomplete")
        for i in EVAL:
            self.capture_custom(i, report)
        self.measure(EVAL)
        self.verify_frozen()
