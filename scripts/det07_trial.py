"""One irreversible DET-07 trajectory. Testable with fake paths and a fake clock."""
from det07_plan import ID, STAGES, STARTED, record_gate, require


class FailedCondition(Exception):
    """Valid inputs and execution, but a required condition was not met."""


def empty_report(head, recipe):
    return dict(id=ID, reservation=head, recipe=recipe, workStartedAt=STARTED,
                attempts={"native": 0, "browser": 0}, retries=0, gates=dict.fromkeys(STAGES),
                releaseReady=False, detectorQualification="FAIL", outcome="INCOMPLETE",
                stage="reserved", timeline=[], native={}, stop=None)


def verdict(report):
    for stage in STAGES:
        if report["gates"][stage] is False:
            return "FAIL", stage
        require(report["gates"][stage] is True, "Undecided stage: " + stage)
    checks = report["paired"]
    require(set(checks) == {"stepComponents", "lossGap", "features", "raw", "post", "controls"}
            and all(type(x) is bool for x in checks.values()), "Incomplete independent comparison")
    return ("PASS", None) if all(checks.values()) else ("FAIL", "independentComparison")


def measure(report, checkpoint, consume, reference_factory, paired_factory):
    require(report["attempts"] == {"native": 0, "browser": 0} and report["retries"] == 0
            and report["gates"] == dict.fromkeys(STAGES) and report["outcome"] == "INCOMPLETE", "Already consumed")
    try:
        consume("native")
        report["attempts"]["native"] = 1
        checkpoint("native source load")
        native = reference_factory(report["native"])
        ok = record_gate(report, "initial", native.prepare())
        checkpoint("initial boxes and replacement")
        if ok:
            ok = record_gate(report, "nativeTrain", native.train(checkpoint))
            checkpoint("native training verdict")
        if ok:
            consume("browser")
            report["attempts"]["browser"] = 1
            checkpoint("browser start")
            paired_factory(native, report, checkpoint).execute()
        report["outcome"], report["stop"] = verdict(report)
    except FailedCondition as error:
        # The attempted stage failed. Subsequent stages still have no observation.
        stage = next(key for key in STAGES if report["gates"][key] is None)
        record_gate(report, stage, False)
        report.update(outcome="FAIL", stop=str(error))
    except BaseException as error:
        report.update(outcome="STOPPED", stop=f"{type(error).__name__}: {str(error)[:240]}")
        raise
