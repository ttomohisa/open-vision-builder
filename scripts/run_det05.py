"""Bounded DET-05 controller. No implicit run, resume, hyperparameters or retry."""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

import det05_assets as assets
from det05_assets import ASSETS, PLAN, ROOT, STORE, d, digest, write
from det05_compare import Paired
from det05_metrics import check
from det05_reference import Native, RUN

REGISTRATION = Path("docs/verification/2026-12-31-det05-registration.json")
BUDGET = PLAN["budget"]
START = dt.datetime.fromisoformat(PLAN["startedAt"]).timestamp()
STOP = START + 60 * (BUDGET["workMinutes"] - BUDGET["reservedMinutes"])


def utc():
    return dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds")


def command(*args):
    return subprocess.check_output(args, text=True, cwd=ROOT).strip()


def deadline():
    check(START <= time.time() < STOP, "Outside the registered UTC work window")
    check(not RUN.exists(), "Attempt already consumed")


def versions():
    python = {}
    for line in (ROOT / "scripts/requirements-detector.txt").read_text().splitlines():
        if "==" in line and not line.startswith("#"):
            name, expected = line.split("==")
            python[name] = importlib.metadata.version(name)
            check(python[name] == expected, "Dependency " + name)
    packages = {}
    for name in ("@jax-js/jax", "@playwright/test", "onnxruntime-web", "onnx-buf", "vite", "@bufbuild/protobuf"):
        packages[name] = json.loads((ROOT / "node_modules" / name / "package.json").read_text())["version"]
    node = command("node", "--version")
    check(node.startswith("v24.") and packages["onnxruntime-web"] == "1.30.0" and packages["@jax-js/jax"] == "0.1.27",
          "Unexpected browser dependencies")
    check(sys.version_info[:2] == (3, 12) and torch.get_num_threads() == torch.get_num_interop_threads() == 1,
          "Python or PyTorch thread count")
    threads = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                              "NUMEXPR_NUM_THREADS")}
    check(set(threads.values()) == {"1"}, "CPU thread configuration")
    cpu = next(x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
               if x.startswith("model name"))
    return {"os": platform.freedesktop_os_release()["PRETTY_NAME"], "kernel": platform.release(),
            "arch": platform.machine(), "cpu": cpu, "cpuLimit": Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
            "memoryBytesLimit": Path("/sys/fs/cgroup/memory.max").read_text().strip(),
            "python": platform.python_version(), "detectorPython": python, "node": node, "packages": packages,
            "cpuThreads": threads, "pytorchIntraInter": [1, 1], "ortCpuIntraInter": [1, 1],
            "wasmThreads": {"jax": 1, "ort": 1}}


def validate_assets():
    assets.check_sources()
    recipe = json.loads((ASSETS / "recipe.json").read_text())
    check(recipe["plan"] == assets.PLAN_HASH and recipe["id"] == PLAN["id"] and recipe["classes"] == 1
          and recipe["classIds"] == PLAN["classIds"] and recipe["checkpoint"] == PLAN["checkpoint"], "Recipe")
    files = {f"{i}.{ext}" for i in range(8) for ext in ("png", "json", "f32")}
    files.update(("head.json", "complete.onnx", "prefix.onnx"))
    check(files == recipe["files"].keys(), "Asset set")
    for folder, group in [(ROOT, "code"), (ASSETS, "files")]:
        for name, sha in recipe[group].items():
            check(d.sha256_file(folder / name) == sha, name)
    for ext in ("f32", "png"):
        check(len({recipe["files"][f"{i}.{ext}"] for i in range(8)}) == 8, "Duplicate inputs")
    check([p["parameter"] for p in recipe["parameters"]] == assets.ref.TRAINABLE, "Trainable keys")
    return recipe


def fingerprint(implementation):
    recipe = validate_assets()
    check(shutil.which("strace") and shutil.disk_usage(STORE).free > 1024**3, "Offline tracer or disk")
    check(command("git", "merge-base", PLAN["base"], implementation) == PLAN["base"], "Comparison base")
    browser = json.loads(command("node", "scripts/det05_browser.mjs", "--check"))
    return {"implementation": implementation, "base": PLAN["base"], "plan": assets.PLAN_HASH,
            "recipe": d.sha256_file(ASSETS / "recipe.json"), "checkpoint": recipe["checkpoint"],
            "sourceAndTools": recipe["code"], "assets": recipe["files"],
            "parameters": recipe["parameters"], "frozenState": recipe["frozenState"],
            "projection": recipe["projection"], "lqe": recipe["frozenLqe"], "toleranceSources": PLAN["evidence"],
            "split": digest([PLAN["train"], PLAN["evaluation"]]), "order": digest(PLAN["order"]),
            "outputTolerance": digest(PLAN["outputTolerance"]), "environment": versions(), **browser}


def reserve(head):
    deadline()
    check(not (ROOT / REGISTRATION).exists() and not (STORE / "registration.json").exists(), "Already registered")
    registration = {"registeredAt": utc(), "id": PLAN["id"], "attempt": 1, "retries": 0,
                    "detectorQualification": "FAIL", "releaseReady": False,
                    "workStartedAt": PLAN["startedAt"], "budget": BUDGET, "fingerprint": fingerprint(head)}
    (STORE / "registration.json").write_text(json.dumps(registration, indent=2, ensure_ascii=False) + "\n")
    print("Registration SHA-256", d.sha256_file(STORE / "registration.json"))


def run(head):
    deadline()
    registration = json.loads((ROOT / REGISTRATION).read_text())
    implementation = command("git", "rev-parse", "HEAD^")
    check(head == command("git", "rev-parse", "@{upstream}") and
          command("git", "diff", "--name-only", implementation, head) == str(REGISTRATION),
          "Must be exactly the saved registration commit")
    check(d.sha256_file(ROOT / REGISTRATION) == d.sha256_file(STORE / "registration.json")
          and registration["attempt"] == 1 and registration["retries"] == 0
          and registration["fingerprint"] == fingerprint(implementation), "Registration mismatch")
    frozen = registration["fingerprint"]
    deadline()
    RUN.mkdir(exist_ok=False)
    start = time.monotonic()
    duration = min(STOP - time.time(), BUDGET["totalRuntimeSeconds"])
    write(RUN / "attempt.json", {**{k: frozen[k] for k in ("recipe", "chromium", "code")},
                                 "stopAt": (time.time() + duration) * 1000})
    status = {"reservation": head, "recipe": frozen["recipe"], "startedAt": utc(), "attempts": {"native": 0, "browser": 0},
              "retries": 0, "releaseReady": False, "detectorQualification": "FAIL", "outcome": "INCOMPLETE",
              "stage": "reserved", "native": {}, "timeline": []}

    def checkpoint(stage):
        elapsed = time.monotonic() - start
        status.update(stage=stage, elapsedSeconds=elapsed)
        status["timeline"].append([stage, round(elapsed, 3)])
        write(RUN / "status.json", status)
        print(stage, round(elapsed, 3), flush=True)
        check(elapsed < duration and time.time() < STOP, "Time limit")

    def interrupt(signum, frame):
        raise TimeoutError(f"Stopped by signal {signum}")

    def offline(event, args):
        if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo", "urllib.Request"):
            raise RuntimeError("Unexpected communication in numerical reference")

    sys.addaudithook(offline)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
        signal.signal(sig, interrupt)
    signal.setitimer(signal.ITIMER_REAL, duration)
    try:
        status["attempts"]["native"] = 1
        checkpoint("native strict load and training inputs")
        reference = Native(validate_assets())
        reference.prepare(status["native"])
        checkpoint("verified replacement and initial coverage")
        reference.train(status["native"], checkpoint)
        checkpoint("native passed")
        status["attempts"]["browser"] = 1
        checkpoint("browser initialization")
        passed = Paired(reference, status).execute(checkpoint)
        validate_assets()
        checkpoint("all planned comparisons")
        status.update(outcome="PASS" if passed else "FAIL", stop=None if passed else "Composite criteria outside limits")
    except BaseException as exc:
        status.update(outcome="STOPPED", stop=f"{type(exc).__name__}: {str(exc)[:250]}")
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        status.update(finishedAt=utc(), elapsedSeconds=time.monotonic() - start)
        write(RUN / "status.json", status)
        print(status["outcome"], status.get("stop"), flush=True)
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Check prepared assets and module import only")
    group.add_argument("--reserve", action="store_true", help="Write one pre-measurement registration")
    group.add_argument("--run", action="store_true", help="Consume the registered attempt permanently")
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    head = command("git", "rev-parse", "HEAD")
    if args.check:
        data = fingerprint(head)
        print("Preflight only, no trial.", data["recipe"], data["chromium"])
        return 0
    check(not command("git", "status", "--porcelain"), "Dirty tree")
    if args.reserve:
        reserve(head)
        return 0
    return run(head)


if __name__ == "__main__":
    sys.exit(main())
