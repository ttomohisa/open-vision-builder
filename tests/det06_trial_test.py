"""Exercise the same one-shot control flow with no model, images or subprocesses."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from det06_plan import STAGES, record_gate
from det06_trial import empty_report, measure, verdict


def fake_run(fail=None, numerical=True):
    report = empty_report("commit", "recipe")
    native, browser = Mock(), Mock()
    native.return_value.prepare.return_value = fail != "initial"
    native.return_value.train.return_value = fail != "nativeTrain"

    def paired():
        for stage in STAGES[2:]:
            if not record_gate(report, stage, fail != stage):
                return
        report["paired"] = {k: True for k in ("stepComponents", "lossGap", "features", "raw", "post", "controls")}
        report["paired"]["features"] = numerical

    browser.return_value.execute.side_effect = paired
    measure(report, lambda stage: None, native, browser)
    return report, native, browser


class Det06Trial(unittest.TestCase):
    def test_initial_failure_never_updates(self):
        r, native, browser = fake_run("initial")
        native.return_value.train.assert_not_called()
        browser.assert_not_called()
        self.assertEqual(r["attempts"], {"native": 1, "browser": 0})
        self.assertEqual(r["stop"], "initial")
        self.assertIsNone(r["gates"]["nativeTrain"])

    def test_failed_stage_never_falls_through_or_runs_twice(self):
        for index, stage in enumerate(STAGES):
            r, native, browser = fake_run(stage)
            self.assertEqual(r["outcome"], "FAIL")
            self.assertEqual(r["stop"], stage)
            self.assertEqual(list(r["gates"].values()), [True]*index + [False] + [None]*(4-index))
            self.assertEqual(r["attempts"], {"native": 1, "browser": int(index >= 2)})
            self.assertEqual(r["retries"], 0)
            with self.assertRaises(ValueError):
                measure(r, lambda s: None, native, browser)
            self.assertEqual(native.call_count, 1)
            self.assertEqual(browser.call_count, int(index >= 2))

    def test_unexpected_failure_permanently_consumes_started_path(self):
        r = empty_report("a", "b")
        native = Mock(side_effect=ValueError("bad fingerprint"))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            measure(r, lambda s: None, native, None)
        self.assertEqual(r["attempts"], {"native": 1, "browser": 0})
        self.assertEqual(list(r["gates"].values()), [None]*5)
        with self.assertRaises(ValueError):
            measure(r, lambda s: None, native, None)
        native.assert_called_once()

    def test_detection_does_not_waive_numerical_comparison(self):
        r, _, _ = fake_run(numerical=False)
        self.assertTrue(all(r["gates"].values()))
        self.assertEqual(r["outcome"], "FAIL")
        self.assertEqual(r["stop"], "independentComparison")
        r["paired"] = {}
        with self.assertRaises(ValueError):
            verdict(r)

    def test_success_cannot_change_existing_qualification(self):
        r, _, _ = fake_run()
        self.assertIsNone(r["stop"])
        self.assertEqual(r["outcome"], "PASS")
        self.assertFalse(r["releaseReady"])
        self.assertEqual(r["detectorQualification"], "FAIL")
