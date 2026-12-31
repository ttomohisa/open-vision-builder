"""Model-free DET-06 regressions. Only artificial boxes, logits and losses."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import det06_metrics as m
import det06_plan as p


def mock(*positions):
    logits = np.full((300, 1), -10, dtype=np.float32)
    boxes = np.tile(np.asarray([.1, .1, .01, .01], np.float32), (300, 1))
    for q, (x, y, s, _) in enumerate(positions):
        boxes[q] = [(x+s/2)/320, (y+s/2)/240, s/320, s/240]
        logits[q] = 1
    return {"logits": logits, "boxes": boxes}


def inspect(i, *positions):
    raw = mock(*positions)
    return m.image_metrics(i, raw, raw["logits"]-2)


class Det06Metrics(unittest.TestCase):
    def test_distinct_queries_and_inclusive_overlap(self):
        self.assertEqual(m.coverage(np.array([[.5, .5], [.4, .4]]))["pairs"], 1)
        self.assertEqual(m.coverage(np.array([[.9, .5], [.5, .2]]))["pairs"], 2)
        regions = [{"kind": k} for k in ["P", "P", "T", "B"]]
        matrix = np.array([[.5, .5, 0, 0], [.6, 0, .8, 0], [0, .5, 0, 0],
                           [0, 0, .5, 0], [0, 0, 0, .5], [0, 0, .499, 0]])
        self.assertEqual(list(m.assign(range(6), matrix, regions)),
                         ["TP", "duplicate", "TP", "T", "B", "background"])

    def test_peak_and_confuser_attribution(self):
        left, right = p.layout(41)[1]
        r = inspect(41, right, left, left)
        self.assertEqual((r["tp"], r["fp"], r["fn"], r["pairs"]), (1, 2, 0, 1))
        self.assertEqual(r["fpKinds"], {"T": 1, "B": 0, "duplicate": 1, "background": 0})
        self.assertEqual(r["peak"]["query"], 0)
        self.assertEqual(r["peak"]["lqeAdded"], 2)
        self.assertEqual(r["regions"][0]["peak"]["rank"], 2)
        self.assertEqual(r["regions"][1]["peak"]["query"], 0)
        self.assertEqual([r[2] for r in r["apCandidates"]], [False, True, False])
        self.assertEqual(inspect(41)["regions"][0]["peak"], None)
        self.assertEqual(inspect(47)["regions"], [])
        self.assertEqual(inspect(43, *p.layout(43)[1])["confusers"], 2)

    def test_low_score_and_top100_do_not_hide_coverage(self):
        raw = mock(*p.layout(32)[1])
        raw["logits"][0] = -2
        r = m.image_metrics(32, raw, raw["logits"])
        self.assertEqual((r["tp"], r["pairs"], len(r["apCandidates"])), (1, 2, 2))
        raw["logits"][2:102] = 2
        r = m.image_metrics(32, raw, raw["logits"])
        self.assertEqual((r["tp"], r["fp"], r["pairs"], len(r["apCandidates"])), (0, 100, 2, 100))
        self.assertEqual(r["regions"][0]["peak"]["rank"], 102)

    def test_splits_and_ap_use_locked_ground_truth(self):
        for ids in (p.TRAIN, p.EVAL):
            rows = {i: inspect(i, *(r for r in p.layout(i)[1] if r[3] == "P")) for i in ids}
            result = m.summarize(ids, rows, {"fp": 0, "fn": 1})
            self.assertEqual(result["tp"], len(ids))
            self.assertTrue(result["meetsCounts"])
            self.assertEqual(result.get("ap50"), 1 if ids == p.EVAL else None)
        self.assertEqual(m.ap50({0: {"apCandidates": []}}, 16), 0)
        rows = {2: {"apCandidates": [[1, .7, True]]}, 1: {"apCandidates": [[2, .7, False]]}}
        self.assertEqual(m.ap50(rows, 1), .5)
        self.assertAlmostEqual(m.ap50({0: {"apCandidates": [[0, .8, True]]}}, 16), 7/101)

    def test_bad_shapes_nonfinite_and_bad_assignment_are_fatal(self):
        raw = mock()
        for value in (np.zeros((1, 300), np.float32), np.full((300, 1), np.inf, np.float32),
                      np.zeros((300, 1), np.float64)):
            with self.assertRaises(ValueError):
                m.image_metrics(0, raw, value)
        raw["boxes"][23, 2] = 0
        with self.assertRaises(ValueError):
            m.image_metrics(0, raw, raw["logits"])
        with self.assertRaises(ValueError):
            m.check_assignment(0, {"predictionIndices": [1, 1], "targetIndices": [0, 1]})

    def test_true_updates_and_training_denominator(self):
        initial = {f"h.{group}.{j}.weight": np.zeros(1, np.float32)
                   for group in ("bbox_embed", "class_embed") for j in range(4)}
        weights = {n: t+1 for n, t in initial.items()}
        self.assertTrue(m.progress(initial, weights, [100]*32, [99]*32)["passed"])
        self.assertFalse(m.progress(initial, weights, [100]*32, [99.01]*32)["passed"])
        self.assertFalse(m.progress(initial, initial, [100]*32, [99]*32)["passed"])
        with self.assertRaises(ValueError):
            m.progress(initial, weights, [100]*4, [99]*4)
