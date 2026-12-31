"""Offline DET-05 gate regression. No checkpoint, inference or training."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import det05_metrics as m


def raw():
    return {"logits": np.full((300, 1), -10, np.float32), "boxes": np.zeros((300, 4), np.float32)}


class Det05Tests(unittest.TestCase):
    def test_order_shape_finiteness_and_reference_denominator(self):
        a = np.asarray([1, 2], np.float32)
        self.assertEqual(m.compare(a[::-1], a, (0, 0.5))["outside"], 1)
        self.assertEqual(m.compare(a, a, (0, 0))["outside"], 0)
        for b in [a[:, None], a.astype(np.float64), np.array([1, np.nan], np.float32)]:
            with self.assertRaises(ValueError):
                m.compare(a, b, (1, 1))

    def test_bias_alone_or_no_learning_fails(self):
        weights = {"h." + kind + "." + field: np.zeros(2, np.float32)
                   for kind in ("class_embed", "bbox_embed") for field in ("weight", "bias")}
        final = {k: v + 1 for k, v in weights.items()}
        self.assertTrue(m.progress(weights, final, [100]*4, [99]*4)["passed"])
        self.assertFalse(m.progress(weights, final, [100]*4, [99.1]*4)["passed"])
        final["h.bbox_embed.weight"][:] = 0
        self.assertFalse(m.progress(weights, final, [100]*4, [50]*4)["passed"])

    def test_no_sorting_clipping_or_suppression_of_tied_queries(self):
        item = raw()
        item["logits"][:] = 0
        item["boxes"][:] = [0, 0.5, 0.5, 0.5]
        objects = m.postprocess(item, 0.3)
        self.assertEqual([r["query"] for r in objects], list(range(100)))
        self.assertEqual(objects[0]["xyxy"], [-80, 60, 80, 180])
        self.assertTrue(m.compare_detections(objects, item))
        self.assertFalse(m.compare_detections(objects[::-1], item))
        objects[0]["score"] += 0.0001
        self.assertFalse(m.compare_detections(objects, item))
        objects[0]["score"] = 0.5
        objects[0]["xyxy"][2] += 1
        self.assertFalse(m.compare_detections(objects, item))

    def test_empty_double_duplicate_and_ap_thresholds(self):
        targets = {i: np.asarray([[0.25 + j / 2, 0.5, 0.25, 0.25] for j in m.PLAN["positiveSlots"][i]],
                                np.float32).reshape(-1, 4) for i in range(4, 8)}
        predictions = {i: raw() for i in targets}
        before = m.quality(predictions, targets)
        self.assertEqual((before["tp"], before["fp"], before["fn"], before["ap50"]), (0, 0, 4, 0))
        for i, boxes in targets.items():
            predictions[i]["boxes"][:len(boxes)] = boxes
            predictions[i]["logits"][:len(boxes)] = 3
        good = m.quality(predictions, targets)
        self.assertEqual(good["ap50"], 1)
        self.assertTrue(m.quality_passed(before, good))
        self.assertFalse(m.quality_passed(good, good))
        predictions[5]["logits"][1] = -2  # counted at AP threshold, missed at 0.3
        missed = m.quality(predictions, targets)
        self.assertEqual((missed["tp"], missed["ap50"]), (3, 1))
        self.assertFalse(m.quality_passed(before, missed))
        predictions[5]["logits"][1] = 3
        predictions[5]["boxes"][1] = targets[5][0]
        duplicate = m.quality(predictions, targets)
        self.assertEqual(duplicate["perImage"][5], {"tp": 1, "fp": 1, "fn": 1})
        predictions[5]["boxes"][1] = targets[5][1]
        predictions[7]["logits"][0] = 3
        predictions[7]["boxes"][0] = targets[5][0]
        empty = m.quality(predictions, targets)
        self.assertEqual((empty["tp"], empty["fp"]), (4, 1))
        self.assertFalse(m.quality_passed(before, empty))
