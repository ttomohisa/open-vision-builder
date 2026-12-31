"""Independent FP32 reference for the paired trial. No CLI and no replay."""
import numpy as np
import torch

import det05_assets as k1
from det05_metrics import OUT, audit_step, compare_named, fp32
from det05_reference import capture, numpy_values, persist_step, trainables
from det06_assets import graph_directory
from det06_metrics import check_assignment, encoder_coverage, image_metrics, progress, summarize
from det06_plan import (ASSETS, EVAL, K1, ORDER, RUN, TRAIN, annotations, count, digest, read,
                        require, sha)
import generate_detector_training_reference as ref
import prepare_detector as d

KEYS = ref.TRAINABLE


def targets(i):
    data = read(ASSETS / f"{i}.json")
    require(data == annotations(i)[0], "Teacher drift")
    return {"labels": torch.tensor(data["targets"]["labels"], dtype=torch.long),
            "boxes": torch.tensor(data["targets"]["boxes"], dtype=torch.float32).reshape(count(i), 4)}


def step(features, weights, config, i):
    """Stateless proposal. Assignment and detached VFL weights are computed in this runtime."""
    require(i in TRAIN, "Never differentiate an evaluation image")
    params = {n: torch.from_numpy(v).requires_grad_(n in KEYS) for n, v in weights.items()}
    x = {n: torch.from_numpy(v) for n, v in features.items()}
    pred = ref.forward(x, params, config)
    losses, matches = ref.loss_and_match(pred, targets(i))
    check_assignment(i, matches)
    pred["boxes"].retain_grad()
    losses["total"].backward()
    gradients = {n: params[n].grad for n in KEYS}
    with torch.no_grad():
        updated = dict(params)
        for n in KEYS:
            rate = K1["optimizer"]["classification" if n in KEYS[-2:] else "localization"]
            updated[n] = params[n] - gradients[n] * rate
        after = ref.forward(x, updated, config)
    return dict(prediction=numpy_values(pred), losses=numpy_values(losses), matches=matches,
                gradients=numpy_values(gradients), updated=numpy_values(trainables(updated)),
                after=numpy_values(after), directBoxGradient=fp32(pred["boxes"].grad.numpy(), (300, 4)))


def feature_hash(data):
    return {n: d.tensor_sha256(t) for n, t in data.items()}


def fingerprint(data):
    return digest(feature_hash(data))


def proposal_digest(item):
    return digest({k: feature_hash(item[k]) for k in ("prediction", "losses", "gradients", "updated", "after")})


def audit(item, current, i):
    check_assignment(i, item["matches"])
    require(set(item["prediction"]) == set(item["after"]) == {"logits", "boxes", "corners"}, "Unexpected output")
    for key, size in (("logits", 1), ("boxes", 4), ("corners", 132)):
        for stage in ("prediction", "after"):
            fp32(item[stage][key], (300, size))
    require(set(item["losses"]) == {"vfl", "l1", "giou", "total"}, "Loss components")
    return {"image": i, "previous": fingerprint(current), "proposal": proposal_digest(item),
            "updated": fingerprint(item["updated"]), **audit_step(item, current, count(i) == 0)}


class Reference:
    def __init__(self, recipe, record):
        self.recipe, self.record = recipe, record
        self.base, _, self.aliases = d.load_source_model(k1.SOURCE)
        self.features, self.outputs, self.steps = {}, {"initial": {}, "final": {}}, []
        self.record.update(encoder={}, prefixHashes={}, outputHashes={}, intact={}, steps=[])

    def prepare(self):
        # Only K=80 vs K=1 at the same initial state. No holdout image is loaded here.
        wrapper = d.export_wrapper(self.base)

        def encoder_shape(_module, _args, output):
            require(tuple(output.enc_outputs_class.shape) == (1, 2000, 80), "COCO encoder shape")

        hook = self.base.model.register_forward_hook(encoder_shape)
        try:
            with graph_directory():
                original = {i: capture(self.base, wrapper, i, original=True) for i in TRAIN}
        finally:
            hook.remove()
        config = k1.customize(self.base, self.aliases)
        self.wrapper = d.export_wrapper(self.base)
        self.config = {**config, "projection": torch.tensor(config["projection"], dtype=torch.float32)}
        self.initial = numpy_values({n: self.base.state_dict()[n].clone() for n in k1.PARAMS})
        self.weights = self.initial.copy()
        head = read(ASSETS / "head.json")
        require(head["config"] == config and self.initial.keys() == head["weights"].keys(), "Head specification")
        for n, arr in self.initial.items():
            expected = head["weights"][n]
            require(expected["shape"] == list(arr.shape)
                    and arr.tobytes() == np.asarray(expected["data"], dtype="<f4").tobytes(), n)
        for i in TRAIN:
            self.extract(i, original[i])
        self.record["identicalCandidatesFeaturesBoxes"] = True
        self.verify_fixed()
        self.record["train"] = {}
        self.measure(TRAIN, "initial")
        return self.record["train"]["initial"]["coverage"]

    def extract(self, i, original=None):
        require(i not in self.features, "Repeated input")
        require(sha(ASSETS / f"{i}.f32") == self.recipe["files"][f"{i}.f32"], "Reference input hash")
        with graph_directory():
            sample = capture(self.base, self.wrapper, i)
        indices = sample["indices"]
        require(indices.shape == (300,) and indices.dtype == np.int64 and len(set(indices)) == 300
                and indices.min() >= 0 and indices.max() < 2000, "Candidate identities")
        if original is not None:
            for n in ["indices", "encoder", "boxes", *k1.FEATURES]:
                require(sample[n].tobytes() == original[n].tobytes(), f"Replacement changed {i}/{n}")
        self.features[i] = {n: sample[n] for n in k1.FEATURES}
        self.record["prefixHashes"][i] = fingerprint(self.features[i])
        self.record["encoder"][i] = {**encoder_coverage(i, sample["encoder"]),
                                     "hash": fingerprint({k: sample[k] for k in ("indices", "encoder")})}
        np.savez(RUN / f"reference-{i}.npz", **sample)

    def verify_fixed(self):
        require(k1.state_digest(self.base, self.aliases, KEYS) == self.recipe["frozenState"], "BN or frozen state")
        require(d.tensor_sha256(self.config["projection"]) == self.recipe["projection"], "Projection")
        require(feature_hash({n: self.weights[n] for n in ref.FROZEN}) == self.recipe["frozenLqe"], "LQE")
        require(all(fingerprint(x) == self.record["prefixHashes"][i] for i, x in self.features.items()),
                "Reference feature mutation")
        require([d.tensor_sha256(self.initial[n]) for n in KEYS] ==
                [p["sha256"] for p in self.recipe["parameters"]], "Initial weights changed")

    @torch.no_grad()
    def measure(self, ids, phase):
        section = self.record["train" if ids == TRAIN else "evaluation"]
        weights = self.initial if phase == "initial" else self.weights
        params = {n: torch.from_numpy(v) for n, v in weights.items()}
        rows, losses = {}, []
        for i in ids:
            x = {n: torch.from_numpy(v) for n, v in self.features[i].items()}
            pred = ref.forward(x, params, self.config)
            raw = numpy_values({n: pred[n] for n in ("logits", "boxes")})
            if phase == "initial":
                with np.load(RUN / f"reference-{i}.npz", allow_pickle=False) as captured:
                    checks = compare_named(raw, {n: captured[n] for n in raw}, OUT)
                self.record["intact"][i] = checks
                require(all(not v["outside"] for v in checks.values()), "Detached head vs intact K=1")
            if ids == TRAIN:
                loss, matching = ref.loss_and_match(pred, targets(i))
                check_assignment(i, matching)
                losses.append(float(fp32(loss["total"].numpy(), ())))
            linear = ref.linear(x["classInput"], params, ref.PREFIX+"class_embed.2").numpy()
            rows[i] = image_metrics(i, raw, linear)
            self.outputs[phase][i] = raw
            self.record["outputHashes"].setdefault(phase, {})[i] = fingerprint(raw)
            np.savez(RUN / f"native-{phase}-{i}.npz", **raw, linear=linear)
        section[phase] = {**summarize(ids, rows, section.get("initial")), "images": rows}
        if ids == TRAIN:
            section[phase]["losses"] = losses

    def train(self, checkpoint):
        train = self.record["train"]
        require(train["initial"]["coverage"] and not self.steps, "Reference training not authorized")
        for number, i in enumerate(ORDER, 1):
            proposal = step(self.features[i], self.weights, self.config, i)
            persist_step(RUN / f"native-step-{number}.npz", proposal)
            self.record["steps"].append(audit(proposal, trainables(self.weights), i))
            self.steps.append(proposal)
            self.weights.update(proposal["updated"])
            self.verify_fixed()
            self.record["steps"][-1]["frozen"] = True
            checkpoint(f"native update {number}")
        self.measure(TRAIN, "final")
        self.verify_fixed()
        self.record["frozen"] = True
        self.record["progress"] = progress(trainables(self.initial), trainables(self.weights),
                                           train["initial"]["losses"], train["final"]["losses"])
        return self.record["progress"]["passed"] and train["final"]["meetsCounts"]

    def evaluate(self):
        require(len(self.steps) == len(ORDER) and "evaluation" not in self.record, "Reference evaluation order")
        self.record["evaluation"] = {}
        for i in EVAL:
            self.extract(i)
        for phase in ("initial", "final"):
            self.measure(EVAL, phase)
        self.verify_fixed()
