"""DET-07. Keep the paired schedule and verdicts, never its trial or working directory."""
import datetime as dt

from det06_plan import (ALL, BUDGET, CONTROLS, DOCS, EVAL, K1, ORDER, ROOT, SOURCES as PAIRED_SOURCES,
                        STAGES, TRAIN, VARIANTS, annotations, count, digest, evaluation_passed,
                        read, record_gate, require, sha, write)

ID = "det07-k1-hard-negatives-v1"
BRANCH = "experiment/det-07-hard-negatives"
BASE = "30cfcd53700a5dcda4110fdcaf331770b98ab8d3"
STARTED = "2026-12-31T04:26:20Z"
START = dt.datetime.fromisoformat(STARTED).timestamp()
STOP = START + 60 * (BUDGET["workMinutes"] - BUDGET["reservedMinutes"])
STEM = "2026-12-31-det07"
DOCUMENT = DOCS / (STEM + "-plan.md")
REGISTRATION = DOCS / (STEM + "-registration.json")
PREVIOUS = DOCS / "2026-12-31-det06-registration.json"
BASELINE = DOCS / "evidence/2026-12-31-det06.json"
STORE = ROOT / "artifacts/det07"
ASSETS = STORE / "assets"
RUN = STORE / "run"
SOURCES = {
    **PAIRED_SOURCES,
    str(DOCUMENT.relative_to(ROOT)): "ce90447cf04ddbaf42789ad5bc987dec3dfd82ed02e827162b12c88459219e84",
    "docs/decisions/0010-hard-negative-weighting.md": "a870e51309e876d127c8aebd4dbf4c52e5860d6a89c00a22e7fa46be91c335de",
    str(PREVIOUS.relative_to(ROOT)): "1ad6a4e1a73dff9f00f8f18bd6cd088633183e596963432b416184e4aa47a573",
    str(BASELINE.relative_to(ROOT)): "bf07792fb250081793026583a00e52c0e13dcd5c291646e16a5b3ec2b908edc6",
}


def check_sources():
    for name, expected in SOURCES.items():
        require(sha(ROOT / name) == expected, "Changed plan, baseline or tolerance: " + name)


def schedule():
    return dict(experiment=ID, train=TRAIN, evaluation=EVAL, order=ORDER, controls=[list(c) for c in CONTROLS],
                optimizer=K1["optimizer"], classIds=K1["classIds"], seed=K1["seed"],
                top=K1["criteria"]["top"], score=K1["criteria"]["score"])


def remaining(now):
    require(START <= now < STOP, "Outside work budget")
    return min(BUDGET["totalRuntimeSeconds"], STOP - now)
