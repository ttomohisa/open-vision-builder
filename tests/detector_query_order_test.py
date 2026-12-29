"""Synthetic D-FINE outputs only. No images, weights or inference."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_detector_query_order import diagnose
from verify_detector_impact_export import compare


def predictions():
    query = np.arange(300, dtype=np.float32)[:, None]
    x = 0.25 + query / 1024
    return {"logits": query / 64 - np.arange(80, dtype=np.float32) / 16,
            "boxes": np.hstack((x, x, x / 2, x / 2))}


def swap(rows):
    result = rows.copy()
    result[[0, 128]] = rows[[128, 0]]
    return result


class QueryOrderDiagnostic(unittest.TestCase):
    def setUp(self):
        self.browser = predictions()
        self.cpu = {name: swap(rows) for name, rows in self.browser.items()}

    def test_swap_keeps_the_ordered_failure_and_does_not_mutate_either_input(self):
        ordered = compare(self.cpu, self.browser)
        for name, count, maximum in [("logits", 160, 2.0), ("boxes", 8, 0.125)]:
            self.assertFalse(ordered[name]["passed"])
            self.assertEqual(ordered[name]["mismatchedValues"], count)
            self.assertEqual(ordered[name]["maxAbsoluteError"], maximum)
        for data in (self.cpu, self.browser):
            for rows in data.values():
                rows.setflags(write=False)
        report = diagnose(self.cpu, self.browser)
        self.assertEqual(report["ordered"], ordered)
        self.assertEqual(report["diagnostic"], {
            "finding": "consistent_with_permutation", "movedQueries": 2,
            "residualQueries": {"logits": 0, "boxes": 0}})

    def test_identical_ordered_summaries_can_hide_a_box_or_nonwinning_logit_change(self):
        ordered = compare(self.cpu, self.browser)
        for name, column, delta, residuals in [
            ("boxes", 3, 1 / 64, {"logits": 0, "boxes": 1}),
            ("logits", 79, 1 / 4, {"logits": 1, "boxes": 0}),
        ]:
            with self.subTest(output=name):
                changed = {key: rows.copy() for key, rows in self.cpu.items()}
                changed[name][0, column] -= delta
                report = diagnose(changed, self.browser)
                self.assertEqual(report["ordered"], ordered)
                self.assertEqual(report["diagnostic"], {
                    "finding": "residual", "movedQueries": 2,
                    "residualQueries": residuals})

    def test_matched_rows_use_the_browser_relative_allowance(self):
        # At browser x = 0.375 this exceeds atol but is inside the 5.75e-5 allowance.
        self.cpu["boxes"][0, 0] += 5e-5
        self.assertEqual(diagnose(self.cpu, self.browser)["diagnostic"]["finding"],
                         "consistent_with_permutation")
        # Browser logit [128, 32] is zero. Reversing the reference would mask this difference.
        self.cpu["logits"][0, 32] = 2.0001e-4
        self.assertEqual(diagnose(self.cpu, self.browser)["diagnostic"]["residualQueries"],
                         {"logits": 1, "boxes": 0})

    def test_incompatible_permutations_are_not_matched_separately(self):
        self.cpu["logits"] = self.browser["logits"].copy()
        self.assertEqual(diagnose(self.cpu, self.browser)["diagnostic"], {"finding": "inconclusive"})

    def test_repeated_rows_and_reuse_of_one_partner_are_inconclusive(self):
        for rows in self.cpu.values():
            rows[1] = rows[128]
        self.assertEqual(diagnose(self.cpu, self.browser)["diagnostic"], {"finding": "inconclusive"})
        for rows in self.browser.values():
            rows[1] = rows[0]
        self.assertEqual(diagnose(self.cpu, self.browser)["diagnostic"], {"finding": "inconclusive"})

    def test_within_bounds_in_order_needs_no_pairing(self):
        cpu = predictions()
        cpu["boxes"][0, 0] += 1e-5
        self.assertEqual(diagnose(cpu, self.browser)["diagnostic"], {"finding": "within_bounds_in_order"})

    def test_invalid_tensors_stop_before_comparison(self):
        for case, bad in [
            ("nonfinite", np.full((300, 4), np.nan, dtype=np.float32)),
            ("single row", self.cpu["boxes"][:1]),
            ("wrong dtype", self.cpu["boxes"].astype(np.float64)),
            ("missing", None),
        ]:
            with self.subTest(case=case), self.assertRaises(ValueError):
                diagnose({**self.cpu, "boxes": bad}, self.browser)


if __name__ == "__main__":
    unittest.main()
