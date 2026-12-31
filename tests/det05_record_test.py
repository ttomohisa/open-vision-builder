"""Portable checks of the closed DET-05 record. No ML runtime or artifacts required."""
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/verification"
STEM = "2026-12-31-det05"
REGISTER = DOCS / (STEM + "-registration.json")
PLAN = ROOT / "tests/fixtures/det05-plan.json"
STEPS = DOCS / "evidence" / (STEM + "-steps.csv")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Det05SavedRecord(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = json.loads(REGISTER.read_text())
        cls.report = json.loads((DOCS / "evidence" / (STEM + ".json")).read_text())
        cls.plan = json.loads(PLAN.read_text())
        with STEPS.open(newline="") as stream:
            cls.rows = list(csv.DictReader(stream))

    def test_precommit_and_single_attempt(self):
        r, reg = self.report, self.reg
        fp = reg["fingerprint"]
        self.assertEqual(r["registrationSha256"], sha(REGISTER))
        self.assertEqual(r["stepsSha256"], sha(STEPS))
        self.assertEqual(fp["plan"], sha(PLAN))
        self.assertEqual(fp["toleranceSources"], self.plan["evidence"])
        self.assertEqual(fp["base"], self.plan["base"])
        self.assertEqual(fp["checkpoint"], self.plan["checkpoint"])
        for field in ["implementation", "recipe"]:
            self.assertEqual(fp[field], r[field])
        self.assertEqual(reg["budget"], self.plan["budget"])
        start, registered, measured, end = [datetime.fromisoformat(s) for s in [
            self.plan["startedAt"], reg["registeredAt"], r["startedAt"], r["finishedAt"]]]
        self.assertLess(start, registered)
        self.assertLess(registered, measured)
        self.assertAlmostEqual((end - measured).total_seconds(), r["elapsedSeconds"], delta=0.01)
        self.assertLessEqual(r["elapsedSeconds"], reg["budget"]["totalRuntimeSeconds"])
        self.assertLessEqual((end - start).total_seconds(), 60 * (reg["budget"]["workMinutes"] - reg["budget"]["reservedMinutes"]))
        self.assertEqual(r["attempts"], {"native": 1, "browser": 1})
        self.assertEqual(r["retries"], 0)
        for suffix in ("png", "f32"):
            self.assertEqual(len({fp["assets"][f"{i}.{suffix}"] for i in range(8)}), 8)
        self.assertEqual([p["origin"] for p in fp["parameters"]], ["checkpoint"] * 6 + ["new"] * 2)
        self.assertTrue(r["identicalCandidatesFeaturesBoxes"])

    def test_steps_updates_and_negative_examples(self):
        self.assertEqual(len(self.rows), 32)
        for name in ("native", "browser"):
            rows = [row for row in self.rows if row["path"] == name]
            self.assertEqual([int(row["step"]) for row in rows], list(range(1, 17)))
            self.assertEqual([int(row["image"]) for row in rows], self.plan["order"])
            for row in rows:
                vfl, l1, giou, total = (float(row[k]) for k in ("vfl", "l1", "giou", "total"))
                self.assertAlmostEqual(vfl + 5 * l1 + 2 * giou, total, places=5)
                n = len(self.plan["positiveSlots"][int(row["image"])])
                self.assertEqual(sorted(map(int, row["targets"].split())), list(range(n)))
                self.assertEqual(len(set(row["queries"].split())), n)
                if n == 0:
                    self.assertTrue(vfl > 0 and l1 == giou == 0)
                    self.assertEqual(row["directBoxGradientZero"], "True")
                for group in ("gradients", "deltas"):
                    for j in range(8):
                        norm, peak, count = [float(row[f"{j}.{group}.{m}"]) for m in ("l2", "maxAbsolute", "nonzero")]
                        self.assertTrue(math.isfinite(norm) and norm >= peak >= 0)
                        self.assertEqual(count > 0, peak > 0)
                    if n:
                        for indices in ((0, 2, 4), (6,)):
                            self.assertTrue(any(int(row[f"{j}.{group}.nonzero"]) for j in indices))
            block = self.report[name]
            self.assertTrue(block["frozen"])
            p = block["progress"]
            for i in (0, 16):
                self.assertEqual(len(p[f"perImage{i}"]), 4)
                self.assertAlmostEqual(sum(p[f"perImage{i}"]) / 4, p[f"L{i}"])
            self.assertAlmostEqual((p["L0"] - p["L16"]) / p["L0"], p["reduction"])
            self.assertGreaterEqual(p["reduction"], self.plan["criteria"]["minTrainLossReduction"])
            self.assertTrue(p["passed"])

    def test_separate_controls_vs_independent_prefixes(self):
        r = self.report
        self.assertEqual(sorted(map(int, r["controls"])), self.plan["control"]["steps"])
        self.assertTrue(all(c["passed"] and c["matches"] for c in r["controls"].values()))
        own = r["ownPath"]
        self.assertEqual(own["matched"], 16)
        self.assertLessEqual(own["maximumRelativeLossGap"]["gap"], self.plan["criteria"]["maxOwnLossGap"])
        for k in ("prediction", "losses", "gradients", "updated"):
            self.assertEqual(len(own[k]["outsideByStep"]), 16)
            self.assertEqual(sum(own[k]["outsideByStep"]), sum(own[k]["outsideByTensor"].values()))
        self.assertEqual(own["prediction"]["outsideByStep"][0], 443)
        self.assertEqual(own["updated"]["outsideByStep"], [0] * 9 + [1] * 7)
        self.assertFalse(r["paired"]["stepComponents"])

    def test_held_out_misses_despite_available_candidates(self):
        r = self.report
        for subset in ("train", "evaluation"):
            for k in ("encoder", "initial", "browserInitial"):
                self.assertEqual(sum(r["samples"][str(i)][k]["pairs"] for i in self.plan[subset]), 4)
        for path in ("native", "browser"):
            quality = r["quality"][path]
            for k in ("initial", "final"):
                score = quality[k]
                self.assertEqual([score[n] for n in ("tp", "fp", "fn")], [0, 0, 4])
                self.assertEqual([score["perImage"][str(i)]["fn"] for i in self.plan["evaluation"]], [1, 2, 1, 0])
            self.assertGreater(quality["final"]["ap50"], quality["initial"]["ap50"])
            self.assertFalse(quality["passed"])
        peaks = [r["samples"][str(i)]["maxScore"]["browser"] for i in self.plan["evaluation"]]
        self.assertLess(max(peaks), self.plan["criteria"]["score"])
        self.assertLess(peaks[1], peaks[3])  # Two objects vs empty, with the same global threshold.

    def test_portable_file_does_not_imply_cpu_parity(self):
        r = self.report
        self.assertTrue(r["export"]["embedded"] and r["export"]["checker"])
        self.assertEqual(r["export"]["bindings"], 8)
        self.assertEqual(set(r["export"]["parameters"]), {w["parameter"] for w in self.reg["fingerprint"]["parameters"]})
        self.assertEqual(len(r["samples"]), 8)
        for pair, expected in (("browser/fresh", 8), ("browser/cpu", 1), ("fresh/cpu", 1)):
            self.assertEqual(sum(all(row["pairs"][pair][key]["outside"] == 0 for key in ("logits", "boxes"))
                                 for row in r["samples"].values()), expected)
        self.assertEqual(r["kit"], {"images": self.plan["evaluation"], "networkCalls": 0, "passed": True})
        self.assertTrue(r["trainNetwork"]["matched"] and r["freshNetwork"]["matched"])
        self.assertFalse(r["paired"]["portable"])
        self.assertEqual(r["outcome"], "FAIL")
        self.assertEqual(r["detectorQualification"], "FAIL")
        self.assertFalse(r["releaseReady"])
