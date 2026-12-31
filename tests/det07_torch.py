"""Arithmetic tests only. Run in the detector venv (no model assets or scene data)."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from det07_audit import inspect_weights
from det07_loss import extra_weight, loss_and_match, smaller_overlap
from det07_plan import ROOT

LEFT = [.25, .5, .25, .25]
RIGHT = [.75, .5, .25, .25]
FAR = [.5, .125, .25, .125]


def example(truth=(), boxes=(), z=()):
    logits = torch.zeros(300, 1)
    logits[:len(z), 0] = torch.tensor(z, dtype=torch.float32)
    b = torch.tensor([*boxes, *([FAR]*(300-len(boxes)))])
    raw = dict(logits=logits.requires_grad_(), boxes=b.requires_grad_())
    targets = dict(review="complete" if truth else "empty", labels=torch.zeros(len(truth), dtype=torch.long),
                   boxes=torch.tensor(truth, dtype=torch.float32).reshape(-1, 4))
    return raw, targets


def inspect(raw, t, matches, weights, flags=()):
    return inspect_weights({k: v.detach().numpy() for k, v in raw.items()}, t["boxes"].numpy(), matches, weights, flags)


class NativeLoss(unittest.TestCase):
    def test_mock_head_update_and_evidence_round_trip(self):
        # No checkpoint, extracted features, generated images or experiment labels.
        import det07_audit as checks
        import det07_reference as native
        import summarize_det07 as saved
        rng = np.random.default_rng(16)
        def tiny(*shape):
            return rng.uniform(-.05, .15, shape).astype("<f4")
        config = dict(queries=300, bins=33, topK=2, projection=torch.linspace(-1, 1, 33), regScale=4)
        features = dict(bboxInput=tiny(300, 3), classInput=tiny(300, 3), residualCorners=tiny(300, 132),
                        references=np.tile(np.array([LEFT, RIGHT, FAR], "<f4"), (100, 1)))
        weights = {}
        names = native.KEYS + native.ref.FROZEN
        for j, (out, size) in enumerate([(3, 3), (3, 3), (132, 3), (1, 3), (4, 12), (1, 4)]):
            weights[names[2*j]] = tiny(out, size)
            weights[names[2*j+1]] = tiny(out) + np.float32(.1)
        current = native.trainables(weights)
        head = {"weights": {n: dict(shape=list(v.shape), data=v.flatten().tolist()) for n, v in current.items()}}
        with tempfile.TemporaryDirectory(dir=ROOT / "artifacts") as temp:
            path = Path(temp)
            (path / "head.json").write_text(json.dumps(head))
            for i, truth in ((0, [LEFT, RIGHT]), (3, [])):
                (path / f"{i}.json").write_text(json.dumps({"targets": {"boxes": truth}}))
                with patch.object(native, "targets", return_value=example(truth)[1]), \
                        patch.object(checks, "ASSETS", path), patch.object(saved, "ASSETS", path), \
                        patch.object(saved, "RUN", path):
                    item = native.step(features, weights, config, i)
                    row = native.audit(item, current, i)
                    self.assertGreater(row["weighting"]["increased"], 0)
                    self.assertEqual(row["weighting"]["protected"] > 0, bool(truth))
                    self.assertTrue(row["sgdExact"])
                    self.assertEqual(row["directBox"]["nonzero"] > 0, bool(truth))
                    self.assertGreater(row["gradients"][native.KEYS[4]]["nonzero"], 0)
                    self.assertGreater(row["gradients"][native.KEYS[6]]["nonzero"], 0)
                    native.persist_step(path / "mock-step-1.npz", item)
                    saved.verify_steps("mock", [json.loads(json.dumps(row))], native.KEYS)
                    row["weighting"]["increased"] += 1
                    with self.assertRaisesRegex(ValueError, "Weight attribution"):
                        saved.verify_steps("mock", [row], native.KEYS)

    def test_score_boundaries_and_derivative_limit(self):
        for p in [.15-1e-7, .15, .15+1e-7, .30-1e-7, .30, .30+1e-7]:
            r = 0 if p <= .15 else 1 if p >= .30 else (p-.15)/.15
            self.assertEqual(extra_weight(p, 0), .75*r*p*(1-p))
        self.assertAlmostEqual(extra_weight(2/3, 0)*2/3, 1/9)
        self.assertEqual(smaller_overlap([0, .5, .375, .25], LEFT), .25)
        self.assertEqual(smaller_overlap([.5, .5, .25, .25], LEFT), 0)
        self.assertEqual(smaller_overlap([.25, .5, 1, 1], LEFT), 1)

    def test_assigned_zero_is_never_a_negative(self):
        raw, t = example([LEFT])
        losses, matches, weights = loss_and_match(raw, t)
        losses["total"].backward()
        q, = matches["predictionIndices"]
        self.assertEqual(weights["base"][q, 0], 0)
        self.assertEqual(weights["applied"][q, 0], 0)
        self.assertEqual(raw["logits"].grad[q, 0], 0)
        stats, flags = inspect(raw, t, matches, weights, [(q, "background")])
        self.assertEqual(flags, {str(q): "assigned"})
        self.assertEqual(stats["increased"], 299)

    def test_normalize_once_for_two_targets_and_protect_near_either(self):
        raw, t = example([LEFT, RIGHT], [LEFT, RIGHT, [.75, .5, .125, .125], [.375, .5, .25, .25],
                                                [.4375, .5, .25, .25]])
        losses, matches, weights = loss_and_match(raw, t)
        losses["total"].backward()
        self.assertEqual(matches, dict(predictionIndices=[0, 1], targetIndices=[0, 1]))
        self.assertEqual(weights["applied"][:6, 0].tolist(), [1., 1., .1875, .1875, .28125, .375])
        self.assertEqual(raw["logits"].grad[:6, 0].tolist(), [-.25, -.25, .046875, .046875, .0703125, .09375])
        self.assertTrue(torch.equal(raw["boxes"].grad[2:], torch.zeros(298, 4)))
        self.assertAlmostEqual(losses["vfl"].item(), float(weights["applied"].sum())*math.log(2)/2, places=4)
        stats, flags = inspect(raw, t, matches, weights, [(2, "duplicate"), (4, "background"), (5, "T")])
        self.assertEqual((stats["protected"], stats["partial"], stats["full"]), (2, 1, 295))
        self.assertEqual(flags, {"2": "protected", "4": "partial", "5": "full"})
        self.assertAlmostEqual(stats["extraVfl"], stats["extraWeight"]*math.log(2)/2)
        weights["applied"][2] = .3
        with self.assertRaisesRegex(ValueError, "protected"):
            inspect(raw, t, matches, weights)

    def test_empty_has_real_detached_bce_gradients_and_no_direct_box_gradient(self):
        raw, t = example(z=[-100, -3, -1, 0, 100])
        losses, matches, weights = loss_and_match(raw, t)
        losses["total"].backward()
        self.assertEqual(matches, dict(predictionIndices=[], targetIndices=[]))
        self.assertTrue(torch.equal(raw["boxes"].grad, torch.zeros(300, 4)))
        self.assertEqual(losses["l1"].item(), 0)
        self.assertEqual(losses["giou"].item(), 0)
        self.assertGreater(losses["vfl"].item(), 0)
        self.assertTrue(torch.equal(raw["logits"].grad, torch.from_numpy(weights["applied"])*raw["logits"].sigmoid()))
        self.assertEqual(raw["logits"].grad[3, 0], .1875)
        self.assertEqual(weights["base"][:2].tobytes(), weights["applied"][:2].tobytes())
        stats, _ = inspect(raw, t, matches, weights)
        self.assertEqual((stats["unassigned"], stats["full"], stats["increased"]), (300, 298, 297))
        self.assertEqual(weights["base"][-1], .1875)
        self.assertEqual(weights["applied"][-1], .375)

    def test_invalid_or_unreviewed_inputs_fail_before_matching(self):
        raw, t = example()
        for bad in [dict(t, review="unreviewed"), dict(t, review="complete"), dict(t, boxes=torch.zeros(1, 4)),
                    example([LEFT, RIGHT, LEFT])[1], example([[.5, .6, .1, 0.]])[1]]:
            with self.assertRaises(ValueError):
                loss_and_match(raw, bad)
        for bad in [dict(raw, logits=torch.zeros(300, 2)), dict(raw, boxes=raw["boxes"].double()),
                    example(z=[np.nan])[0], example(boxes=[[.5, .5, -1., 1.]])[0]]:
            with self.assertRaises(ValueError):
                loss_and_match(bad, t)


if __name__ == "__main__":
    unittest.main()
