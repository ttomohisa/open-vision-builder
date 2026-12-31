"""Portable checks of the closed DET-06 record. Standard library, no Git or model runtime."""
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import unittest

DOCS = Path(__file__).resolve().parents[1] / "docs/verification"
STEM = "2026-12-31-det06"
REG = DOCS / (STEM + "-registration.json")
RESULT = DOCS / "evidence" / (STEM + ".json")
STEPS = DOCS / "evidence" / (STEM + "-steps.csv")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def targets(i):
    return [2, 1, 1, 0][i % 4]


class Det06Record(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = json.loads(REG.read_bytes())
        cls.fp = cls.reg["fingerprint"]
        cls.report = json.loads(RESULT.read_bytes())
        cls.native = cls.report["native"]
        cls.train = cls.native["train"]
        with STEPS.open(newline="") as stream:
            cls.rows = list(csv.DictReader(stream))

    def test_registration_precedes_one_finite_attempt(self):
        r = self.report
        self.assertEqual(sha(REG), r["registrationSha256"])
        self.assertEqual(sha(REG), "1ad6a4e1a73dff9f00f8f18bd6cd088633183e596963432b416184e4aa47a573")
        self.assertEqual(sha(RESULT), "bf07792fb250081793026583a00e52c0e13dcd5c291646e16a5b3ec2b908edc6")
        self.assertEqual(sha(STEPS), r["stepsSha256"])
        self.assertEqual(self.fp["plan"], sha(DOCS / (STEM + "-plan.md")))
        self.assertEqual(self.fp["base"], "bc65095023d13b874be41db071dd979d7a142ac9")
        self.assertEqual(r["implementation"], "e8bcf25eed69453a87756768dae91ec0779dd459")
        self.assertEqual(r["reservation"], "a7d97e69aa2ee94c92afd1cf25d2e2a09c4ad555")
        self.assertEqual(r["receipt"], {"head": r["reservation"], "registrationSha256": sha(REG), "pr": self.reg["pr"]})
        for k in ("recipe", "implementation"):
            self.assertEqual(r[k], self.fp[k])
        self.assertEqual(r["id"], self.reg["id"])
        self.assertEqual(r["workStartedAt"], self.reg["workStartedAt"])
        start, registered, measured, end = map(datetime.fromisoformat, (
            r["workStartedAt"], self.reg["registeredAt"], r["startedAt"], r["finishedAt"]))
        self.assertTrue(start < registered < measured < end)
        self.assertAlmostEqual((registered-start).total_seconds(), self.reg["workSecondsAtRegistration"], delta=.01)
        self.assertEqual(self.reg["budget"], {"workMinutes": 90, "reservedMinutes": 10,
                                              "totalRuntimeSeconds": 1200, "attemptsPerPath": 1, "retries": 0})
        self.assertAlmostEqual((end-measured).total_seconds(), r["elapsedSeconds"], delta=.01)
        self.assertAlmostEqual((end-start).total_seconds(), r["workSeconds"], delta=.01)
        self.assertLess(r["workSeconds"], 80*60)
        self.assertLess(r["elapsedSeconds"], r["limitSeconds"])
        self.assertEqual(r["limitSeconds"], 1200)
        self.assertEqual(self.reg["attemptsBefore"], {"native": 0, "browser": 0})
        self.assertEqual(r["attempts"], {"native": 1, "browser": 0})
        self.assertEqual(r["retries"], 0)

    def test_new_inputs_unchanged_graph_and_split(self):
        old = json.loads((DOCS / "2026-12-31-det05-registration.json").read_bytes())["fingerprint"]
        fp = self.fp
        for k in ("parameters", "projection", "lqe", "frozenState", "checkpoint", "outputTolerance"):
            self.assertEqual(fp[k], old[k])
        self.assertEqual([v["origin"] for v in fp["parameters"]], ["checkpoint"]*6 + ["new"]*2)
        for f in ("prefix.onnx", "complete.onnx", "head.json"):
            self.assertEqual(old["assets"][f], fp["assets"][f])
        self.assertEqual(len(fp["assets"]), 148)
        self.assertIn("regions.json", fp["assets"])
        for suffix in (".f32", ".png"):
            self.assertEqual(len({fp["assets"][str(i)+suffix] for i in range(48)} |
                                 {old["assets"][str(i)+suffix] for i in range(8)}), 56)
        self.assertEqual(fp["targetCounts"], [targets(i) for i in range(48)])
        self.assertEqual(fp["split"], digest([list(range(32)), list(range(32, 48))]))
        self.assertEqual(fp["controls"], digest([[s, i] for s in (0, 64, 128) for i in (8, 11)]))

    def test_candidates_and_raw_comparisons_are_training_only(self):
        n = self.native
        self.assertTrue(n["identicalCandidatesFeaturesBoxes"])
        ids = set(map(str, range(32)))
        for group in (n["encoder"], n["intact"], n["prefixHashes"], *n["outputHashes"].values()):
            self.assertEqual(set(group), ids)
        for pair in n["intact"].values():
            self.assertEqual(set(pair), {"boxes", "logits"})
            for stat in pair.values():
                self.assertEqual(stat, {"outside": 0, "firstFlatIndex": None, "maxAbsolute": 0})
        for record in self.train.values():
            self.assertTrue(record["coverage"])
            self.assertEqual((record["pairs"], record["objects"]), (32, 32))
        for record in (n["encoder"], self.train["initial"]["images"], self.train["final"]["images"]):
            self.assertEqual(set(record), ids)
            for image, row in record.items():
                self.assertEqual(row["pairs"], targets(int(image)))
                self.assertEqual(len(row["maxIoU"]), row["pairs"])
                self.assertTrue(all(.5 <= x <= 1 for x in row["maxIoU"]))

    def test_trajectory_matches_order_and_update_history(self):
        self.assertEqual(self.native["stepCount"], len(self.rows))
        order = [4*((i+3*k+2*e) % 8)+(k+e) % 4 for e in range(4) for i in range(8) for k in range(4)]
        self.assertEqual(digest(order), self.fp["order"])
        self.assertEqual([int(r["image"]) for r in self.rows], order)
        initial = {p["parameter"]: p["sha256"] for p in self.fp["parameters"]}
        previous = digest(initial)
        for n, row in enumerate(self.rows, 1):
            self.assertEqual((row["path"], int(row["step"]), row["frozen"]), ("native", n, "True"))
            self.assertEqual(row["previous"], previous)
            for k in ("previous", "proposal", "updated"):
                self.assertRegex(row[k], r"^[a-f0-9]{64}$")
            previous = row["updated"]
            count = targets(int(row["image"]))
            queries = list(map(int, row["queries"].split()))
            self.assertEqual(len(set(queries)), count)
            self.assertEqual(len(queries), count)
            self.assertTrue(all(0 <= q < 300 for q in queries))
            self.assertEqual(sorted(map(int, row["targets"].split())), list(range(count)))
            vfl, l1, giou, total = (float(row[k]) for k in ("vfl", "l1", "giou", "total"))
            self.assertAlmostEqual(vfl + 5*l1 + 2*giou, total, places=5)
            if not count:
                self.assertTrue(vfl > 0 and l1 == giou == 0)
                self.assertEqual(row["directBoxGradientZero"], "True")
            else:
                self.assertEqual((row["boxesChanged"], row["logitsChanged"]), ("True", "True"))
            for group in ("gradients", "deltas"):
                for j in range(8):
                    norm, peak, nz = [float(row[f"{j}.{group}.{k}"]) for k in ("l2", "maxAbsolute", "nonzero")]
                    self.assertTrue(math.isfinite(norm) and norm >= peak >= 0)
                    self.assertEqual(nz > 0, peak > 0)
                if count:
                    for indices in [(0, 2, 4), (6,)]:
                        self.assertTrue(any(int(row[f"{j}.{group}.nonzero"]) for j in indices))

    def test_real_updates_and_loss_reduction(self):
        p = self.native["progress"]
        self.assertTrue(p["passed"] and self.native["frozen"])
        self.assertEqual(set(p["finalDelta"]), {k["parameter"] for k in self.fp["parameters"]})
        for row in p["finalDelta"].values():
            self.assertGreater(row["nonzero"], 0)
        for j, phase in ((0, "initial"), (128, "final")):
            values = p["perImage"+str(j)]
            self.assertEqual(len(values), 32)
            self.assertEqual(values, self.train[phase]["losses"])
            self.assertAlmostEqual(sum(values)/len(values), p["L"+str(j)])
        self.assertAlmostEqual(1-p["L128"]/p["L0"], p["reduction"])
        self.assertAlmostEqual(p["reduction"], .7281025702173233)

    def test_compare_peaks_and_recount_errors(self):
        initial, final = self.train["initial"], self.train["final"]
        self.assertEqual((initial["tp"], initial["fp"], initial["fn"]), (0, 0, 32))
        self.assertTrue(all(r["peak"]["score"] < .30 for r in initial["images"].values()))
        errors, by_variant, scenes, regions = Counter(), Counter(), Counter(), Counter()
        for key, row in final["images"].items():
            i = int(key)
            detections = row["detections"]
            self.assertEqual(len(set(q for q, _ in detections)), len(detections))
            # Every positive was ranked ahead of extra detections in this sample.
            self.assertEqual([k for _, k in detections[:targets(i)]], ["TP"]*targets(i))
            flags = Counter(k for _, k in detections)
            self.assertEqual((row["tp"], row["fn"]), (targets(i), 0))
            self.assertEqual(flags.pop("TP", 0), row["tp"])
            self.assertEqual(flags, Counter(row["fpKinds"]))
            self.assertEqual(flags.total(), row["fp"])
            self.assertEqual(row["confusers"], flags["B"] + flags["T"])
            errors.update(flags)
            by_variant[i % 4] += flags.total()
            scenes[i % 4] += int(bool(flags))
            self.assertEqual(sum(a["kind"] == "P" for a in row["regions"]), targets(i))
            for area in row["regions"]:
                regions[area["kind"]] += 1
                peak = area["peak"]
                self.assertEqual(detections[peak["rank"]-1], [peak["query"], "TP" if area["kind"] == "P" else area["kind"]])
                self.assertAlmostEqual(peak["logit"], peak["linear"] + peak["lqeAdded"])
                self.assertAlmostEqual(peak["score"], 1/(1+math.exp(-peak["logit"])))
                self.assertGreaterEqual(peak["score"], .30)
        self.assertEqual(regions, Counter(P=32, B=12, T=12))
        self.assertEqual(scenes, Counter({0: 8, 1: 8, 2: 7, 3: 6}))
        self.assertEqual(errors, Counter(background=55, duplicate=1, B=12, T=12))
        self.assertEqual(by_variant, Counter({0: 23, 1: 21, 2: 20, 3: 16}))
        self.assertEqual((final["tp"], final["fp"], final["fn"]), (32, errors.total(), 0))

    def test_threshold_cannot_meet_both_requirements(self):
        images = self.train["final"]["images"]
        weak = images["12"]["regions"][1]
        strong = images["27"]["regions"][1]
        self.assertEqual((weak["kind"], strong["kind"]), ("P", "B"))
        self.assertEqual((weak["peak"]["rank"], strong["peak"]["rank"]), (2, 1))
        self.assertAlmostEqual(weak["peak"]["score"], .48490269591817825)
        self.assertAlmostEqual(strong["peak"]["score"], .675009105866342)
        self.assertLess(weak["peak"]["score"], strong["peak"]["score"])
        self.assertEqual([i for i in range(3, 32, 4) if images[str(i)]["fp"]], [3, 7, 11, 19, 23, 27])
        self.assertEqual(sum(images[str(i)]["confusers"] for i in range(32) if i % 4 in (1, 2)), 12)

    def test_gate_failed_and_later_work_absent(self):
        r, final = self.report, self.train["final"]
        images = final["images"]
        # Apply the published thresholds directly to the recorded image counts.
        rules = {
            "recall": final["tp"] >= 24 and final["fn"] <= 8,
            "fp": final["fp"] <= 8,
            "both": all(images[str(i)]["tp"] == 2 for i in range(0, 32, 4)),
            "empty": all(images[str(i)]["fp"] == 0 for i in range(3, 32, 4)),
            "mixed": all(images[str(i)]["tp"] + images[str(i+1)]["tp"] >= 1 for i in range(1, 32, 4)),
            "confusers": all(images[str(i)]["confusers"] == 0 for i in range(32) if i % 4 in (1, 2)),
        }
        self.assertEqual(final["criteria"], rules)
        self.assertEqual({k for k, ok in rules.items() if not ok}, {"fp", "empty", "confusers"})
        self.assertFalse(final["meetsCounts"])
        self.assertEqual(r["gates"], {"initial": True, "nativeTrain": False, "browserTrain": None,
                                     "evaluation": None, "portable": None})
        self.assertEqual(r["stop"], "nativeTrain")
        self.assertEqual(r["outcome"], "FAIL")
        self.assertNotIn("evaluation", self.native)
        self.assertNotIn("ap50", final)
        for k in ("browser", "paired", "controls", "ownPath", "export", "reload", "kit"):
            self.assertNotIn(k, r)
        self.assertFalse(r["releaseReady"])
        self.assertEqual(r["detectorQualification"], "FAIL")
