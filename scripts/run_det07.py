"""Closed single-use experiment. No default mode, CI invocation, retry or resume."""
import argparse
import os
import signal
import sys
import time

import torch

from det07_assets import validate_assets
from det07_compare import Paired
from det07_plan import (BASE, BRANCH, ID, REGISTRATION, RUN, START, STOP, STORE, digest, read, remaining,
                        require, sha, write)
from det07_reference import Reference
from det07_registration import command, fingerprint, register, source_hashes, utc, verify_registration
from det07_trial import empty_report, measure


def receipt(path, phase, head, pr):
    # Only the operator, outside the offline process, reads the Draft back from GitHub.
    data = read(path)
    checksum = sha(REGISTRATION)
    marker = f"<!-- {ID} {phase} {head} {checksum} -->"
    require(data["url"] == pr and data["head_sha"] == head and data["base_sha"] == BASE
            and data["base"] == "main" and data["head"] == BRANCH and data["draft"] is True
            and data["state"] == "open" and data["body"].splitlines()[0] == marker, "Missing remote receipt")
    return dict(pr=pr, phase=phase, head=head, registrationSha256=checksum,
                updatedAt=data["updated_at"], bodyDigest=digest(data["body"]))


def interrupt(signum, frame):
    raise TimeoutError(f"Signal {signum}")


def offline(event, args):
    if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo", "urllib.Request"):
        raise RuntimeError("Unexpected communication in reference")


def run(head, number):
    reg = verify_registration(head, number)
    fp, pr = reg["fingerprint"], reg["pr"]
    reservation = receipt(STORE / "reserved.json", "reserved", head, pr)
    RUN.mkdir(exist_ok=False)
    report = empty_report(head, fp["recipe"])
    report.update(implementation=fp["implementation"], registrationSha256=sha(REGISTRATION),
                  receipt=reservation, consumed={}, reservedAt=utc(), workSecondsAtReservation=round(time.time()-START, 3))
    write(RUN / "status.json", report)
    started = limit = None

    def consume(path):
        # A fresh remote receipt is mandatory at each boundary. Chromium cannot be allocated speculatively.
        nonlocal started, limit
        proof = RUN / (path + ".json")
        require(not proof.exists(), "Premature consumption record")
        print("Exclusive slot. Awaiting PR receipt:", path, flush=True)
        require(sys.stdin.readline().strip() == path, "Missing operator acknowledgment")
        report["consumed"][path] = receipt(proof, path, head, pr)
        available = remaining(time.time())
        if path == "native":
            started, limit = time.monotonic(), available
            report.update(startedAt=utc(), monotonicStart=started, limitSeconds=limit)
            signal.setitimer(signal.ITIMER_REAL, limit)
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

    sys.addaudithook(offline)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
        signal.signal(sig, interrupt)
    signal.setitimer(signal.ITIMER_REAL, STOP-time.time())
    try:
        measure(report, checkpoint, consume, lambda record: Reference(validate_assets(), record), Paired)
        require(validate_assets()["files"] == fp["assets"] and source_hashes() == fp["sourceAndTools"], "Drift")
        require(time.monotonic()-started < limit and time.time() < STOP, "Time limit")
    except BaseException as exc:
        report.update(outcome="STOPPED", stop=f"{type(exc).__name__}: {str(exc)[:240]}")
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        finished = time.monotonic()
        report.update(finishedAt=utc(), monotonicEnd=finished, elapsedSeconds=None if started is None else finished-started,
                      workSeconds=round(time.time()-START, 3))
        write(RUN / "status.json", report)
        print(report["outcome"], report["stop"], report["attempts"], report["gates"], flush=True)
    return 0 if report["outcome"] == "PASS" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="No inference. Hash checks and training teachers only.")
    modes.add_argument("--register", type=int, metavar="DRAFT_NUMBER")
    modes.add_argument("--run", type=int, metavar="DRAFT_NUMBER")
    args = parser.parse_args()
    require(not os.environ.get("CI") and not RUN.exists(), "Forbidden in CI or after reservation")
    remaining(time.time())
    torch.set_num_interop_threads(1)
    head = command("git", "rev-parse", "HEAD")
    if args.check:
        fp = fingerprint(head)
        print("No inference.", fp["recipe"], fp["chromium"], fp["det06Comparison"])
        return 0
    if args.register is not None:
        register(head, args.register)
        return 0
    return run(head, args.run)


if __name__ == "__main__":
    sys.exit(main())
