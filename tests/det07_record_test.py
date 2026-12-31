"""Verify the closed DET-07 record with stdlib only. Never import a model, controller or Git."""
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import struct
import unittest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/verification"
STEM = "2026-12-31-det07"
REG = DOCS / (STEM + "-registration.json")
RESULT = DOCS / "evidence" / (STEM + ".json")
STEPS = DOCS / "evidence" / (STEM + "-steps.csv")
TRAIN = list(range(32))
PHASES = ("initial", "final")
KINDS = ("B", "T", "duplicate", "background")
COUNTS = ("unassigned", "protected", "partial", "full", "increased")
INCREMENTS = ("extraWeight", "extraVfl")
SHA = r"^[0-9a-f]{64}$"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fp32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def objects(i):
    return (2, 1, 1, 0)[i % 4]


def recount(images, ids):
    """Recount from each query's decision, independently of the scene summaries."""
    decisions = [Counter(label for _, label in images[str(i)]["detections"]) for i in ids]
    counts = sum(decisions, Counter())
    truth = sum(map(objects, ids))
    return dict(tp=counts["TP"], fp=counts.total()-counts["TP"], fn=truth-counts["TP"],
                pairs=sum(images[str(i)]["pairs"] for i in ids),
                recall=counts["TP"]/truth if truth else None,
                fpImages=sum(d.total() > d["TP"] for d in decisions),
                both=sum(d["TP"] == 2 for d in decisions) if any(objects(i) == 2 for i in ids) else None,
                **{k: counts[k] for k in KINDS})


class Det07Record(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg, cls.report = read(REG), read(RESULT)
        cls.fp, cls.native = cls.reg["fingerprint"], cls.report["native"]
        cls.train = cls.native["train"]
        cls.old = read(DOCS / "evidence/2026-12-31-det06.json")["native"]
        with STEPS.open(newline="") as f:
            cls.rows = list(csv.DictReader(f))

    def test_identity_and_unchanged_inputs(self):
        r, fp = self.report, self.fp
        self.assertEqual(sha(REG), "08faa5be150628d12a3f2593a3b9a23dab9f0fe72272fa878bb830ceb9a6f88e")
        self.assertEqual(sha(RESULT), "9f8e382f6c76c7a648d00098a2d0974bbbd05df9936514b321fb695d7e4b5901")
        self.assertEqual(sha(STEPS), r["stepsSha256"])
        self.assertEqual(r["registrationSha256"], sha(REG))
        self.assertEqual(r["id"], "det07-k1-hard-negatives-v1")
        self.assertEqual(self.reg["id"], r["id"])
        self.assertEqual(fp["base"], "30cfcd53700a5dcda4110fdcaf331770b98ab8d3")
        self.assertEqual(r["implementation"], "8ddd8ec83be4dbe42a6b6e44f58f9f3e994e0808")
        self.assertEqual(r["reservation"], "4ba682f6ec11d8d4596752a8d8ec22ff6904be51")
        for key in ("implementation", "recipe"):
            self.assertEqual(fp[key], r[key])
        self.assertEqual(fp["plan"], sha(DOCS / (STEM + "-plan.md")))
        for name, checksum in fp["toleranceSources"].items():
            self.assertEqual(sha(ROOT / name), checksum, name)
        old = read(DOCS / "2026-12-31-det06-registration.json")["fingerprint"]
        for key in ("checkpoint", "revision", "provenance", "assets", "parameters", "frozenState", "projection",
                    "lqe", "split", "order", "controls", "targetCounts", "outputTolerance", "chromium"):
            self.assertEqual(fp[key], old[key], key)
        self.assertEqual(len(fp["assets"]), 148)
        self.assertEqual([p["origin"] for p in fp["parameters"]], ["checkpoint"]*6 + ["new"]*2)
        self.assertEqual(fp["split"], digest([TRAIN, list(range(32, 48))]))
        self.assertEqual(fp["controls"], digest([[s, i] for s in (0, 64, 128) for i in (8, 11)]))
        self.assertEqual(fp["targetCounts"], list(map(objects, range(48))))
        self.assertEqual(fp["browserTeacherIds"], TRAIN)
        self.assertEqual(fp["preflightGets"], 2)
        changed = [k for k, v in old["sourceAndTools"].items() if fp["sourceAndTools"][k] != v]
        self.assertEqual(changed, ["src/ml/detection/head.ts"])
        self.assertEqual(fp["det06Comparison"]["changedSharedSources"], changed)
        env = fp["environment"]
        self.assertEqual({k for k, v in old["environment"].items() if env[k] != v}, {"cpu", "torchCpuCapability"})
        self.assertEqual(env["torchCpuCapability"], "AVX2")
        self.assertEqual(env["pytorchIntraInter"], [1, 1])
        self.assertEqual(env["wasmThreads"], {"jax": 1, "ort": 1})

    def test_pr_receipts_before_loading_and_one_attempt(self):
        r, reg = self.report, self.reg
        self.assertEqual(reg["pr"], "https://github.com/ttomohisa/open-vision-builder/pull/39")
        self.assertEqual(reg["attemptsBefore"], dict(native=0, browser=0))
        self.assertEqual(set(r["consumed"]), {"native"})
        self.assertEqual(r["attempts"], dict(native=1, browser=0))
        self.assertEqual((reg["retries"], r["retries"]), (0, 0))
        for phase, receipt in (("reserved", r["receipt"]), ("native", r["consumed"]["native"])):
            self.assertEqual(receipt["phase"], phase)
            self.assertEqual(receipt["head"], r["reservation"])
            self.assertEqual(receipt["registrationSha256"], sha(REG))
            self.assertEqual(receipt["pr"], reg["pr"])
            self.assertRegex(receipt["bodyDigest"], SHA)
        self.assertNotEqual(r["receipt"]["bodyDigest"], r["consumed"]["native"]["bodyDigest"])
        self.assertEqual(reg["budget"], dict(workMinutes=90, reservedMinutes=10, totalRuntimeSeconds=1200,
                                             attemptsPerPath=1, retries=0))
        self.assertEqual(r["workStartedAt"], reg["workStartedAt"])
        times = list(map(datetime.fromisoformat, [r["workStartedAt"], reg["registeredAt"], r["receipt"]["updatedAt"],
                     r["reservedAt"], r["consumed"]["native"]["updatedAt"], r["startedAt"], r["finishedAt"]]))
        self.assertTrue(all(a < b for a, b in zip(times, times[1:])))
        for t, seconds in [(times[1], reg["workSecondsAtRegistration"]), (times[3], r["workSecondsAtReservation"]),
                           (times[-1], r["workSeconds"])]:
            self.assertAlmostEqual((t-times[0]).total_seconds(), seconds, delta=.01)
        self.assertEqual(r["elapsedSeconds"], r["monotonicEnd"]-r["monotonicStart"])
        self.assertAlmostEqual((times[-1]-times[-2]).total_seconds(), r["elapsedSeconds"], delta=.01)
        self.assertEqual(r["limitSeconds"], 1200)
        self.assertTrue(0 < r["elapsedSeconds"] < r["limitSeconds"] and r["workSeconds"] < 80*60)

    def test_coverage_and_training_only_outputs(self):
        n = self.native
        self.assertTrue(n["identicalCandidatesFeaturesBoxes"])
        ids = set(map(str, TRAIN))
        self.assertEqual(set(n["outputHashes"]), set(PHASES))
        for part in (n["encoder"], n["intact"], n["prefixHashes"], *n["outputHashes"].values()):
            self.assertEqual(set(part), ids)
        for pair in n["intact"].values():
            self.assertEqual(set(pair), {"logits", "boxes"})
            for stat in pair.values():
                self.assertEqual(stat, dict(firstFlatIndex=None, maxAbsolute=0, outside=0))
        for images in (n["encoder"], *(self.train[p]["images"] for p in PHASES)):
            self.assertEqual(set(images), ids)
            for i, row in images.items():
                self.assertEqual(row["pairs"], objects(int(i)))
                self.assertEqual(len(row["maxIoU"]), row["pairs"])
                self.assertTrue(all(.5 <= m <= 1 for m in row["maxIoU"]))
        # The two CPU environments did not reproduce identical feature bytes across experiments.
        self.assertTrue(all(v != self.old["prefixHashes"][k] for k, v in n["prefixHashes"].items()))
        self.assertTrue(all(v != self.old["outputHashes"]["initial"][k]
                            for k, v in n["outputHashes"]["initial"].items()))

    def test_order_assignments_and_all_eight_hash_chains(self):
        order = [4*((i+3*k+2*e) % 8) + (k+e) % 4 for e in range(4) for i in range(8) for k in range(4)]
        self.assertEqual((self.native["stepCount"], len(self.rows)), (128, 128))
        self.assertEqual(digest(order), self.fp["order"])
        self.assertEqual([int(x["image"]) for x in self.rows], order)
        params = self.fp["parameters"]
        initial = {p["parameter"]: p["sha256"] for p in params}
        previous = initial
        for number, row in enumerate(self.rows, 1):
            self.assertEqual((row["path"], int(row["step"]), row["sgdExact"], row["frozen"]),
                             ("native", number, "True", "True"))
            self.assertRegex(row["proposal"], SHA)
            before, after = ({p["parameter"]: row[f"{j}.{side}Hashes"] for j, p in enumerate(params)}
                             for side in ("before", "after"))
            self.assertEqual(before, previous)
            self.assertEqual((row["previous"], row["updated"]), (digest(before), digest(after)))
            for j, name in enumerate(before):
                self.assertRegex(after[name], SHA)
                self.assertEqual(before[name] != after[name], int(row[f"{j}.deltas.nonzero"]) > 0)
            previous = after
            n = objects(int(row["image"]))
            queries = list(map(int, row["queries"].split()))
            self.assertEqual((len(queries), len(set(queries))), (n, n))
            self.assertTrue(all(0 <= q < 300 for q in queries))
            self.assertEqual(sorted(map(int, row["targets"].split())), list(range(n)))
        self.assertTrue(all(previous[k] != v for k, v in initial.items()))

    def test_real_sgd_gradients_and_empty_images(self):
        empty, lqe_updates, box_changes = 0, 0, 0
        for row in self.rows:
            n = objects(int(row["image"]))
            vfl, l1, giou, total = (float(row[k]) for k in ("vfl", "l1", "giou", "total"))
            self.assertEqual(fp32(fp32(vfl+fp32(5*l1))+fp32(2*giou)), total)
            self.assertGreater(vfl, 0)
            for part in ["directBox"] + [f"{j}.{kind}" for j in range(8) for kind in ("gradients", "deltas")]:
                norm, peak, nz = (float(row[f"{part}.{k}"]) for k in ("l2", "maxAbsolute", "nonzero"))
                self.assertTrue(math.isfinite(norm) and norm >= peak >= 0 and nz >= 0)
                self.assertEqual(nz > 0, peak > 0)
            position = lambda key: any(int(row[f"{j}.{key}.nonzero"]) > 0 for j in (0, 2, 4))
            self.assertTrue(position("gradients"))
            if n:
                self.assertTrue(position("deltas"))
                self.assertTrue(all(int(row[f"6.{part}.nonzero"]) > 0 for part in ("gradients", "deltas")))
                self.assertEqual((row["logitsChanged"], row["boxesChanged"]), ("True", "True"))
            else:
                empty += 1
                self.assertEqual((l1, giou, row["directBoxGradientZero"], float(row["directBox.l2"])), (0, 0, "True", 0))
                lqe_updates += position("deltas")
                box_changes += row["boxesChanged"] == "True"
        self.assertEqual((empty, lqe_updates, box_changes), (32, 29, 20))

    def test_weight_increases_on_real_updates(self):
        totals = self.native["weighting"]
        for row in self.rows:
            n = objects(int(row["image"]))
            remaining, protected, partial, full, increased = (int(row[k]) for k in COUNTS)
            self.assertEqual(remaining, 300-n)
            self.assertTrue(0 <= increased <= partial+full <= partial+full+protected <= remaining)
            self.assertEqual(row["baseSha256"] != row["appliedSha256"], increased > 0)
            for field in INCREMENTS:
                self.assertTrue(math.isfinite(float(row[field])) and float(row[field]) >= 0)
                self.assertEqual(float(row[field]) > 0, increased > 0)
            if not n:
                self.assertEqual(protected+partial, 0)
        for key in COUNTS+INCREMENTS:
            self.assertAlmostEqual(sum(float(v[key]) for v in self.rows), totals[key])
        self.assertEqual(tuple(totals[k] for k in COUNTS), (38272, 261, 0, 241, 241))
        self.assertEqual(sum(int(row["increased"]) > 0 for row in self.rows), totals["updatesWithIncrease"])
        self.assertEqual(totals["updatesWithIncrease"], 60)
        self.assertEqual([sum(int(row["increased"]) for row in self.rows if int(row["image"]) % 4 == v)
                          for v in range(4)], [0, 52, 60, 129])

    def test_loss_reduction_and_final_weights(self):
        p = self.native["progress"]
        self.assertTrue(p["passed"] and self.native["frozen"])
        self.assertEqual(set(p["finalDelta"]), {k["parameter"] for k in self.fp["parameters"]})
        for d in p["finalDelta"].values():
            self.assertTrue(d["nonzero"] > 0 and d["l2"] >= d["maxAbsolute"] > 0)
        for count, phase in zip((0, 128), PHASES):
            values = p[f"perImage{count}"]
            self.assertEqual(len(values), 32)
            self.assertEqual(values, self.train[phase]["losses"])
            self.assertAlmostEqual(sum(values)/32, p[f"L{count}"])
        self.assertAlmostEqual((p["L0"]-p["L128"])/p["L0"], p["reduction"])
        self.assertGreaterEqual(p["reduction"], .01)
        self.assertAlmostEqual(p["reduction"], .6953921331566845)

    def test_peaks_protection_and_error_types(self):
        for phase in PHASES:
            data = self.train[phase]
            reasons, kinds, areas = Counter(), Counter(), Counter()
            for key, row in data["images"].items():
                n = objects(int(key))
                self.assertNotIn("apCandidates", row)
                detections = row["detections"]
                self.assertEqual(len({q for q, _ in detections}), len(detections))
                self.assertTrue(len(detections) <= 100 and all(0 <= q < 300 for q, _ in detections))
                self.assertEqual(row["peak"]["rank"], 1)
                self.assertEqual(row["peak"]["score"] >= .30, bool(detections))
                self.assertEqual(row["tp"] + row["fn"], n)
                self.assertEqual([k for _, k in detections[:row["tp"]]], ["TP"]*row["tp"])
                flags = Counter(k for _, k in detections if k != "TP")
                self.assertEqual(row["fp"], flags.total())
                self.assertEqual(flags, Counter(row["fpKinds"]))
                self.assertEqual(row["confusers"], flags["B"]+flags["T"])
                kinds.update(flags)
                self.assertEqual(set(row["fpWeighting"]), {str(q) for q, k in detections if k != "TP"})
                assigned = row["matches"]["predictionIndices"]
                self.assertEqual((len(assigned), len(set(assigned))), (n, n))
                self.assertEqual(sorted(row["matches"]["targetIndices"]), list(range(n)))
                if phase == "final":
                    self.assertEqual(set(assigned), {q for q, k in detections if k == "TP"})
                for q, label in detections:
                    if label != "TP":
                        why = row["fpWeighting"][str(q)]
                        self.assertEqual(why == "assigned", q in assigned)
                        reasons[why] += 1
                        if label in ("B", "T"):
                            self.assertEqual(why, "full")
                self.assertEqual([a["maxIoU"] for a in row["regions"] if a["kind"] == "P"], row["maxIoU"])
                for region in row["regions"]:
                    areas[region["kind"]] += 1
                    self.assertEqual(region["maxIoU"] >= .5, region["peak"] is not None)
                for point in [row["peak"], *(a["peak"] for a in row["regions"] if a["peak"] is not None)]:
                    self.assertTrue(1 <= point["rank"] <= 300 and 0 <= point["query"] < 300)
                    self.assertAlmostEqual(point["linear"]+point["lqeAdded"], point["logit"])
                    self.assertAlmostEqual(1/(1+math.exp(-point["logit"])), point["score"])
                    if point["score"] >= .30 and point["rank"] <= 100:
                        self.assertEqual(detections[point["rank"]-1][0], point["query"])
            self.assertEqual(areas, Counter(P=32, B=12, T=12))
            self.assertEqual(reasons, Counter(data["fpWeighting"]))
            self.assertEqual(reasons, Counter() if phase == "initial" else Counter(protected=30, full=26))
            self.assertEqual(kinds, Counter() if phase == "initial" else Counter(B=11, T=12, duplicate=1, background=32))

    def test_each_scene_and_image_against_sealed_det06(self):
        for phase in PHASES:
            new = self.train[phase]["images"]
            old = self.old["train"][phase]["images"]
            diff = self.report["vsDet06"][phase]
            groups = {"all": TRAIN, **{name: TRAIN[i::4] for i, name in enumerate(("PP", "PN", "NP", "NN"))}}
            for part, batches in (("scenes", groups), ("images", {str(i): [i] for i in TRAIN})):
                self.assertEqual(diff[part].keys(), batches.keys())
                for key, ids in batches.items():
                    self.assertEqual(diff[part][key], dict(det06=recount(old, ids), det07=recount(new, ids)))
            misses = [i for i in TRAIN if new[str(i)]["fn"] > old[str(i)]["fn"]]
            self.assertEqual(misses, diff["newMisses"])
            self.assertEqual(misses, [])
            if phase == "final":
                self.assertEqual(sum(new[i]["fp"] < old[i]["fp"] for i in new), 19)
                self.assertTrue(all(new[i]["fp"] <= old[i]["fp"] for i in new))
                self.assertEqual(recount(old, TRAIN)["fp"]-recount(new, TRAIN)["fp"], 24)

    def test_gates_and_terminal_absences(self):
        r = self.report
        for phase, expected in zip(PHASES, [(0, 0, 32), (32, 56, 0)]):
            t = self.train[phase]
            imgs = t["images"]
            counts = recount(imgs, TRAIN)
            self.assertEqual(tuple(counts[k] for k in ("tp", "fp", "fn")), expected)
            self.assertEqual(tuple(t[k] for k in ("tp", "fp", "fn")), expected)
            self.assertTrue(t["coverage"] and t["pairs"] == t["objects"] == 32)
            checks = dict(recall=t["tp"] >= 24 and t["fn"] <= 8, fp=t["fp"] <= 8,
                          both=counts["both"] == 8, empty=all(imgs[str(i)]["fp"] == 0 for i in TRAIN[3::4]),
                          mixed=all(any(imgs[str(4*g+k)]["tp"] == 1 for k in (1, 2)) for g in range(8)),
                          confusers=not any(imgs[str(i)]["confusers"] for i in TRAIN if i % 4 in (1, 2)))
            self.assertEqual(checks, t["criteria"])
            self.assertEqual(t["meetsCounts"], all(checks.values()))
        self.assertEqual({k for k, passed in checks.items() if not passed}, {"fp", "empty", "confusers"})
        self.assertEqual(recount(imgs, TRAIN[3::4])["fpImages"], 6)
        self.assertEqual(sum(imgs[str(i)]["confusers"] for i in TRAIN if i % 4 in (1, 2)), 11)
        self.assertEqual(r["gates"], dict(initial=True, nativeTrain=False, browserTrain=None,
                                          evaluation=None, portable=None))
        self.assertEqual((r["outcome"], r["stop"], r["stage"]), ("FAIL", "nativeTrain", "native training verdict"))
        self.assertIsNone(self.native["evaluation"])
        for field in ("browser", "paired", "ownPath", "criteria", "export", "reload", "kit", "trainNetwork", "freshNetwork"):
            self.assertIsNone(r[field])
        self.assertEqual(r["detectorQualification"], "FAIL")
        self.assertIs(r["releaseReady"], False)


if __name__ == "__main__":
    unittest.main()
