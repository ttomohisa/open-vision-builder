"""DET-06 split and decision boundaries. No inference or previous-run artifacts."""
import copy
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import det06_plan as p


def fixture(ids):
    rows = {}
    for i in ids:
        n = p.count(i)
        # Exactly 3/4 positives, one extra detection per scene, none on distractors.
        missed = int(i % 4 == 2)
        rows[i] = dict(tp=n-missed, fn=missed, fp=int(i % 4 == 0), pairs=n-missed, confusers=0)
    return rows


class Det06Plan(unittest.TestCase):
    def test_fixed_sources_and_budget(self):
        for name, expected in p.SOURCES.items():
            self.assertEqual(p.sha(p.ROOT / name), expected, name)
        self.assertEqual(p.STOP - p.START, 4800)
        self.assertEqual(p.BUDGET, {"workMinutes": 90, "reservedMinutes": 10, "totalRuntimeSeconds": 1200,
                                    "attemptsPerPath": 1, "retries": 0})

    def test_scenes_and_labels(self):
        self.assertEqual(p.TRAIN + p.EVAL, list(range(48)))
        for ids in [p.TRAIN, p.EVAL]:
            kinds = Counter()
            for block in p.groups(ids):
                self.assertEqual([p.count(i) for i in block], [2, 1, 1, 0])
                self.assertEqual(len({i//4 for i in block}), 1)
                self.assertEqual(len({str(p.layout(i)[0]) for i in block}), 1)
                neg = p.layout(block[-1])[1]
                kinds["".join(sorted(s[-1] for s in neg))] += 1
                for i in block:
                    data, regions = p.annotations(i)
                    self.assertEqual(set(data), {"classIds", "review", "targets"})
                    self.assertEqual(data["review"], "complete" if p.count(i) else "empty")
                    self.assertEqual(data["targets"]["labels"], [0]*p.count(i))
                    self.assertEqual([r["kind"] for r in regions].count("P"), p.count(i))
                    self.assertEqual(len(data["targets"]["boxes"]), 4*p.count(i))
            self.assertEqual(kinds, {k: len(ids)//16 for k in ("BB", "TT", "BT", "––")})
        self.assertEqual(p.annotations(9)[0]["targets"]["boxes"], [104/320, 144/240, 64/320, 64/240])
        self.assertEqual(p.annotations(11)[1][1], {"kind": "T", "xyxy": [184, 64, 240, 120]})

    def test_order(self):
        self.assertEqual(len(p.ORDER), 128)
        for e in range(4):
            epoch = p.ORDER[32*e:32*(e+1)]
            self.assertEqual(sorted(epoch), p.TRAIN)
            for j, image in enumerate(epoch):
                i, k = divmod(j, 4)
                self.assertEqual(divmod(image, 4), ((i + 3*k + 2*e) % 8, (k+e) % 4))
        self.assertEqual(p.CONTROLS, [(0, 8), (0, 11), (64, 8), (64, 11), (128, 8), (128, 11)])

    def test_boundaries_and_denominators(self):
        for ids in [p.TRAIN, p.EVAL]:
            rows = fixture(ids)
            result = p.gates(ids, rows)
            self.assertTrue(result["meetsCounts"] and result["coverage"])
            self.assertEqual((result["tp"], result["fn"], result["fp"]),
                             (len(ids)*3//4, len(ids)//4, len(ids)//4))
            rows[ids[0]]["fp"] += 1
            self.assertFalse(p.gates(ids, rows)["meetsCounts"])
            del rows[ids[-1]]
            with self.assertRaises(ValueError):
                p.gates(ids, rows)

    def test_another_scene_cannot_compensate(self):
        ids = p.EVAL
        for condition, i in [("both", 32), ("mixed", 33), ("empty", 35), ("confusers", 34)]:
            rows = fixture(ids)
            if condition in ("empty", "confusers"):
                rows[32]["fp"] -= 1
                rows[i].update(fp=1, confusers=int(i == 34))
            else:
                rows[38].update(tp=1, pairs=1, fn=0)
                rows[i].update(tp=rows[i]["tp"]-1, pairs=rows[i]["pairs"]-1, fn=1)
            result = p.gates(ids, rows)
            self.assertEqual([k for k, v in result["criteria"].items() if not v], [condition])
            self.assertFalse(result["meetsCounts"])
            if condition == "both":
                self.assertFalse(result["coverage"])

    def test_heldout_requires_both_improvement_and_ap(self):
        rows = fixture(p.EVAL)
        equal = p.gates(p.EVAL, rows, {"fn": 4, "fp": 4})
        improved = p.gates(p.EVAL, rows, {"fn": 5, "fp": 4})
        self.assertFalse(equal["meetsCounts"])
        self.assertTrue(improved["meetsCounts"])
        q = {"initial": {"ap50": 0.02}, "final": dict(improved, ap50=0)}
        pair = {k: copy.deepcopy(q) for k in ("native", "browser")}
        self.assertTrue(all(p.evaluation_passed(pair).values()))
        pair["native"]["initial"]["ap50"] = .021
        self.assertFalse(p.evaluation_passed(pair)["apDrop"])
        pair["native"]["initial"]["ap50"] = .005
        self.assertFalse(p.evaluation_passed(pair)["apGap"])
        pair["native"]["final"].update(equal)
        self.assertFalse(p.evaluation_passed(pair)["detection"])
        with self.assertRaises(ValueError):
            p.evaluation_passed({"browser": q})

    def test_repeated_and_skipped_stages_are_refused(self):
        for stop in range(len(p.STAGES)):
            report = {"gates": dict.fromkeys(p.STAGES)}
            for i, stage in enumerate(p.STAGES):
                if i <= stop:
                    p.record_gate(report, stage, i < stop)
                with self.assertRaises(ValueError):
                    p.record_gate(report, stage, True)
                if i > stop:
                    self.assertIsNone(report["gates"][stage])
