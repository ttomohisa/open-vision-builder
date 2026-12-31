"""Time- and commit-bound DET-06 entry point. Never invoked by CI. No retry or resume."""
import argparse
import datetime as dt
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import torch

from det06_assets import schedule, validate_assets
from det06_compare import Paired
from det06_plan import (ALL, ASSETS, BASE, BUDGET, CONTROLS, DOCUMENT, EVAL, ID, K1, ORDER, REGISTRATION,
                        ROOT, RUN, SOURCES, START, STARTED, STOP, STORE, TRAIN, count, digest, read, require, sha, write)
from det06_reference import Reference
from det06_trial import empty_report, measure
import prepare_detector as d
from run_det05 import versions  # Environment inventory only, not its plan, reservation or run.

LOCAL = STORE / "registration.json"
BRANCH = "experiment/det-06-paired-k1"
PR = "https://github.com/ttomohisa/open-vision-builder/pull/37"


def utc():
    return dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds")


def command(*args):
    return subprocess.check_output(args, text=True, cwd=ROOT, timeout=90).strip()


def budget():
    require(START <= time.time() < STOP and not RUN.exists(), "Attempt consumed or outside work interval")
    require(STOP-time.time() >= BUDGET["totalRuntimeSeconds"], "Cannot reserve full execution interval")


def source_hashes():
    paths = ["scripts/prepare_detector.py", "scripts/generate_detector_training_reference.py",
             "scripts/verify_detector.py", "scripts/requirements-detector.txt", "scripts/run_det05.py",
             "scripts/run_det06.py", "scripts/summarize_det06.py", "public/kit/detect.py", "tests/fixtures/det06-browser.ts", "package-lock.json"]
    for pattern in ("scripts/det05_*.py", "scripts/det06_*.py", "scripts/det06_browser.mjs", "src/ml/detection/*.ts"):
        paths += [str(p.relative_to(ROOT)) for p in ROOT.glob(pattern)]
    return {name: sha(ROOT / name) for name in sorted(paths)}


def fingerprint(commit):
    recipe = validate_assets()
    require(shutil.disk_usage(STORE).free >= 2*1024**3 and shutil.which("strace"), "Storage or tracer")
    require(command("git", "merge-base", BASE, commit) == BASE, "Comparison base")
    environment = versions()
    environment.update(torchCpuCapability=torch.backends.cpu.get_cpu_capability(),
                       strace=command("strace", "--version").splitlines()[0])
    require(all(os.environ.get(k) == "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")),
            "Require offline model loaders")
    browser = json.loads(command("node", "scripts/det06_browser.mjs", "--check"))
    require(browser["targetCounts"] == [count(i) for i in ALL], "DET-01 training/evaluation annotation counts")
    return dict(implementation=commit, base=BASE, plan=sha(DOCUMENT), sourceAndTools=source_hashes(),
                recipe=sha(ASSETS / "recipe.json"), checkpoint=recipe["checkpoint"], revision=d.SOURCE_REVISION,
                provenance={n: h for n, (_, h, _) in d.DOCUMENTS.items()}, assets=recipe["files"],
                parameters=recipe["parameters"], frozenState=recipe["frozenState"], projection=recipe["projection"],
                lqe=recipe["frozenLqe"], toleranceSources=SOURCES, outputTolerance=digest(K1["outputTolerance"]),
                split=digest([TRAIN, EVAL]), order=digest(ORDER), controls=digest(CONTROLS),
                schedule=digest(schedule()), environment=environment, **browser)


def verify_tree(head):
    require(not command("git", "status", "--porcelain") and command("git", "branch", "--show-current") == BRANCH,
            "Expected a clean dedicated worktree")
    require(command("git", "rev-parse", "@{upstream}") == head and command("git", "rev-parse", "origin/main") == BASE,
            "Local tracking mismatch")
    refs = dict(line.split()[::-1] for line in command("git", "ls-remote", "origin", "refs/heads/main",
                                                       "refs/heads/"+BRANCH, "refs/pull/37/head").splitlines())
    require(refs == {"refs/heads/main": BASE, "refs/heads/"+BRANCH: head, "refs/pull/37/head": head}, "Remote moved")


def reserve(head):
    budget()
    require(not LOCAL.exists() and not REGISTRATION.exists(), "Already registered")
    fp = fingerprint(head)
    verify_tree(head)
    budget()
    registration = dict(id=ID, schemaVersion=1, pr=PR, registeredAt=utc(), workStartedAt=STARTED,
                        workSecondsAtRegistration=round(time.time()-START, 3), attemptsBefore={"native": 0, "browser": 0},
                        retries=0, budget=BUDGET, fingerprint=fp, detectorQualification="FAIL", releaseReady=False)
    with LOCAL.open("x") as stream:
        json.dump(registration, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print("Registration only:", sha(LOCAL))


def run(head):
    budget()
    implementation = command("git", "rev-parse", "HEAD^")
    require(command("git", "diff", "--name-status", implementation, head) ==
            "A\t"+str(REGISTRATION.relative_to(ROOT)), "Expected exactly one registration addition")
    reg = read(REGISTRATION)
    require(sha(REGISTRATION) == sha(LOCAL) and reg["id"] == ID and reg["workStartedAt"] == STARTED
            and reg["attemptsBefore"] == {"native": 0, "browser": 0} and reg["budget"] == BUDGET
            and reg["retries"] == 0 and reg["fingerprint"] == fingerprint(implementation), "Registration drift")
    # The single owner records this local receipt only after confirming the reservation in the remote PR.
    receipt = read(STORE / "reservation.json")
    require(receipt == {"pr": PR, "head": head, "registrationSha256": sha(REGISTRATION)}, "Reservation mismatch")
    verify_tree(head)
    budget()
    RUN.mkdir(exist_ok=False)
    fp = reg["fingerprint"]
    report = empty_report(head, fp["recipe"])
    report.update(implementation=implementation, registrationSha256=sha(REGISTRATION), receipt=receipt)
    started = time.monotonic()
    limit = min(BUDGET["totalRuntimeSeconds"], STOP-time.time())
    report.update(startedAt=utc(), limitSeconds=limit)
    write(RUN / "attempt.json", {**{k: fp[k] for k in ("recipe", "chromium", "code")},
                                 "reservation": head, "stopAt": min(STOP, time.time()+limit)*1000})

    def checkpoint(stage):
        elapsed = time.monotonic()-started
        report.update(stage=stage, elapsedSeconds=elapsed)
        report["timeline"].append([stage, round(elapsed, 3)])
        write(RUN / "status.json", report)
        if "update" not in stage or int(stage.split()[-1]) % 16 == 0:
            print(stage, round(elapsed, 3), flush=True)
        require(time.monotonic()-started < limit and time.time() < STOP, "Time limit")

    def interrupt(signum, frame):
        raise TimeoutError(f"Signal {signum}")

    def offline(event, args):
        if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo", "urllib.Request"):
            raise RuntimeError("Unexpected communication in reference")

    sys.addaudithook(offline)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
        signal.signal(sig, interrupt)
    signal.setitimer(signal.ITIMER_REAL, limit-(time.monotonic()-started))
    try:
        measure(report, checkpoint, lambda record: Reference(validate_assets(), record), Paired)
        require(validate_assets()["files"] == fp["assets"] and source_hashes() == fp["sourceAndTools"], "Drift")
        require(time.monotonic()-started < limit and time.time() < STOP, "Time limit")
    except BaseException as exc:
        report.update(outcome="STOPPED", stop=f"{type(exc).__name__}: {str(exc)[:240]}")
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        report.update(finishedAt=utc(), elapsedSeconds=time.monotonic()-started, workSeconds=round(time.time()-START, 3))
        write(RUN / "status.json", report)
        print(report["outcome"], report.get("stop"), report["attempts"], report["gates"], flush=True)
    return 0 if report["outcome"] == "PASS" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="No inference. Validate hashes, imports and teacher metadata.")
    modes.add_argument("--reserve", action="store_true", help="Register a single implementation before any measurement.")
    modes.add_argument("--run", action="store_true", help="Permanently consume the reserved execution.")
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    head = command("git", "rev-parse", "HEAD")
    if args.check:
        fp = fingerprint(head)
        print("Preflight only, no inference.", fp["recipe"], fp["chromium"], fp["schedule"])
        return 0
    verify_tree(head)
    if args.reserve:
        reserve(head)
        return 0
    return run(head)


if __name__ == "__main__":
    sys.exit(main())
