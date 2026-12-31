"""One ordered attempt. Tests inject in-memory fakes, never a real backend."""
from det06_plan import ID, STAGES, STARTED, require, record_gate


def empty_report(head, recipe):
    return dict(id=ID, reservation=head, recipe=recipe, workStartedAt=STARTED,
                attempts={"native": 0, "browser": 0}, retries=0, gates=dict.fromkeys(STAGES),
                releaseReady=False, detectorQualification="FAIL", outcome="INCOMPLETE",
                stage="reserved", timeline=[], native={})


def verdict(report):
    # Null is an explicit "not executed", never agreement by default.
    for key in STAGES:
        if report["gates"][key] is False:
            return "FAIL", key
        require(report["gates"][key] is True, "Incomplete stage: "+key)
    comparisons = report["paired"]
    require(set(comparisons) == {"stepComponents", "lossGap", "features", "raw", "post", "controls"},
            "Incomplete independent comparison")
    if not all(v is True for v in comparisons.values()):
        return "FAIL", "independentComparison"
    return "PASS", None


def measure(report, checkpoint, reference_factory, paired_factory):
    require(report["attempts"] == {"native": 0, "browser": 0} and report["retries"] == 0
            and report["gates"] == dict.fromkeys(STAGES) and report["outcome"] == "INCOMPLETE", "Already consumed")
    report["attempts"]["native"] = 1
    checkpoint("native source load")
    native = reference_factory(report["native"])
    ok = record_gate(report, "initial", native.prepare())
    checkpoint("initial boxes and replacement")
    if ok:
        ok = record_gate(report, "nativeTrain", native.train(checkpoint))
        checkpoint("native training verdict")
    if ok:
        report["attempts"]["browser"] = 1
        checkpoint("browser start")
        paired_factory(native, report, checkpoint).execute()
    report["outcome"], report["stop"] = verdict(report)
