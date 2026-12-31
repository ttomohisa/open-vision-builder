"""DET-07 ordered gates, no real data path. The optional detector venv runs mock arithmetic only."""
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from det05_metrics import audit_step
from det07_audit import update_totals
from det07_plan import (ORDER, ROOT, STAGES, START, STOP, check_sources, record_gate, remaining)
from det07_trial import FailedCondition, empty_report, measure, verdict

PYTHON = ROOT / "artifacts/p1b/.venv-detector/bin/python"


def fake_run(fail=None, numerical=True):
    report = empty_report("sha", "recipe")
    native, paired, consumed = Mock(), Mock(), []
    native.return_value.prepare.return_value = fail != "initial"
    native.return_value.train.return_value = fail != "nativeTrain"

    def execute():
        if fail == "control":
            raise FailedCondition("Same-feature control 0/8 failed")
        for key in STAGES[2:]:
            if not record_gate(report, key, key != fail):
                return
        report["paired"] = dict(stepComponents=True, lossGap=True, features=numerical, raw=True, post=True, controls=True)

    paired.return_value.execute.side_effect = execute
    measure(report, Mock(), consumed.append, native, paired)
    return report, native, paired, consumed


class Det07Tests(unittest.TestCase):
    @unittest.skipUnless(PYTHON.is_file(), "Detector venv needed for separate PyTorch arithmetic suite")
    def test_independent_torch_arithmetic(self):
        subprocess.run([str(PYTHON), "-I", str(ROOT / "tests/det07_torch.py")], check=True, timeout=60)

    def test_pins_and_both_time_limits(self):
        check_sources()
        self.assertEqual(remaining(START), 1200)
        self.assertEqual(STOP - START, 4800)
        self.assertEqual(remaining(STOP - 9), 9)
        for now in [START-1, STOP, STOP+1]:
            with self.assertRaises(ValueError):
                remaining(now)

    def test_all_exits_are_terminal_and_unreached_gates_are_null(self):
        for index, stage in enumerate(STAGES):
            r, native, paired, consumed = fake_run(stage)
            self.assertEqual((r["outcome"], r["stop"]), ("FAIL", stage))
            self.assertEqual(list(r["gates"].values()), [True]*index + [False] + [None]*(4-index))
            self.assertEqual(r["attempts"], dict(native=1, browser=int(index >= 2)))
            self.assertEqual(consumed, ["native", "browser"] if index >= 2 else ["native"])
            if index == 0:
                native.return_value.train.assert_not_called()
            if index < 2:
                paired.assert_not_called()
            with self.assertRaises(ValueError):
                measure(r, Mock(), Mock(), native, paired)
            self.assertEqual(native.call_count, 1)

    def test_control_failure_stops_immediately(self):
        r, _, _, consumed = fake_run("control")
        self.assertEqual(consumed, ["native", "browser"])
        self.assertEqual(r["outcome"], "FAIL")
        self.assertEqual(list(r["gates"].values()), [True, True, False, None, None])
        self.assertIn("control", r["stop"])

    def test_inconclusive_or_missing_receipt_cannot_trigger_later_work(self):
        for at_start in (True, False):
            r = empty_report("a", "b")
            ref, browser = Mock(), Mock()
            consume = Mock(side_effect=ValueError("uncertain") if at_start else None)
            ref.return_value.train.side_effect = TimeoutError("budget")
            with self.assertRaises((ValueError, TimeoutError)):
                ref.return_value.prepare.return_value = True
                measure(r, Mock(), consume, ref, browser)
            self.assertEqual(r["outcome"], "STOPPED")
            self.assertEqual(r["attempts"], dict(native=int(not at_start), browser=0))
            self.assertEqual(r["retries"], 0)
            browser.assert_not_called()
            with self.assertRaises(ValueError):
                measure(r, Mock(), Mock(), ref, browser)

    def test_no_real_increase_is_inconclusive(self):
        rows = [dict(image=i, weighting=dict(unassigned=300, protected=0, partial=0, full=0,
                                            increased=0, extraWeight=0, extraVfl=0)) for i in ORDER]
        with self.assertRaisesRegex(ValueError, "FP32 increase"):
            update_totals(rows)
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            update_totals(rows[::-1])

    def test_independent_differences_do_not_unlock_a_pass_or_abort_later_gates(self):
        r, *_ = fake_run(numerical=False)
        self.assertTrue(all(r["gates"].values()))
        self.assertEqual((r["outcome"], r["stop"]), ("FAIL", "independentComparison"))
        r["paired"]["features"] = None
        with self.assertRaises(ValueError):
            verdict(r)
        r, *_ = fake_run()
        self.assertEqual((r["outcome"], r["detectorQualification"], r["releaseReady"]), ("PASS", "FAIL", False))

    def test_sgd_byte_audit_rejects_one_wrong_rounding(self):
        w = {f"model.decoder.{group}_embed.{i}.weight": np.array([.02, -.1], "<f4")
             for group, n in (("bbox", 6), ("class", 2)) for i in range(n)}
        grad = {k: np.array([1.2, .1], "<f4") for k in w}
        update = {k: x-np.float32(.01 if ".class_embed." in k else .0001)*grad[k] for k, x in w.items()}
        item = dict(gradients=grad, updated=update, matches={"predictionIndices": [], "targetIndices": []},
                    losses={k: np.array(x, "<f4") for k, x in dict(vfl=1, total=1, l1=0, giou=0).items()},
                    prediction={}, after={}, directBoxGradient=np.zeros((300, 4), "<f4"))
        self.assertTrue(audit_step(item, w, True)["directBoxGradientZero"])
        v = next(iter(update.values()))
        v[0] = np.nextafter(v[0], np.float32(1))
        with self.assertRaisesRegex(ValueError, "SGD"):
            audit_step(item, w, True)
