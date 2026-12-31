"""Pre-registration and offline checks. Never starts training or infers on any image."""
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import torch

from det07_assets import validate_assets
from det07_plan import (ALL, ASSETS, BASE, BRANCH, BUDGET, CONTROLS, DOCUMENT, EVAL, ID, K1, ORDER, PREVIOUS,
                        REGISTRATION, ROOT, RUN, SOURCES, START, STARTED, STORE, TRAIN, count, digest,
                        read, remaining, require, schedule, sha)
from det07_portable import dependency_notices
import prepare_detector as d
from run_det05 import versions  # Pinned version inventory only.

LOCAL = STORE / "registration.json"
URL = "https://github.com/ttomohisa/open-vision-builder/pull/"


def utc():
    return dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds")


def command(*args):
    return subprocess.check_output(args, text=True, cwd=ROOT, timeout=90).strip()


def source_hashes():
    paths = set(read(PREVIOUS)["fingerprint"]["sourceAndTools"])
    paths.update(("scripts/run_det07.py", "scripts/summarize_det07.py", "tests/fixtures/det07-browser.ts", "tests/det07_torch.py",
                  "package.json", "scripts/patch-jax-onnx-grid-sample.mjs"))
    for pattern in ("scripts/det07_*", "src/ml/detection/*.ts", "tests/det07*.test.ts", "tests/det07*_test.py"):
        paths.update(str(p.relative_to(ROOT)) for p in ROOT.glob(pattern) if p.is_file())
    return {name: sha(ROOT / name) for name in sorted(paths)}


def dependencies(env):
    # RECORD includes the wheel's file digests. package-lock and the actual JS/WASM bundle are pinned separately.
    def record(name):
        text = importlib.metadata.distribution(name).read_text("RECORD")
        require(text, "Missing distribution inventory: " + name)
        return hashlib.sha256(text.encode()).hexdigest()
    return dict(inferenceNotices={k: sha(v) for k, v in dependency_notices().items()},
                pythonRecords={name: record(name) for name in env["detectorPython"]},
                packageMetadata={name: sha(ROOT / "node_modules" / name / "package.json") for name in env["packages"]},
                chromiumBinary=sha(Path("/usr/lib/chromium/chromium")), chromiumLauncher=sha(Path("/usr/bin/chromium")),
                nodeBinary=sha(Path(shutil.which("node"))))


def comparison(fp):
    old = read(PREVIOUS)["fingerprint"]
    same = ("checkpoint", "revision", "provenance", "assets", "parameters", "frozenState", "projection", "lqe",
            "split", "order", "controls", "targetCounts", "outputTolerance")
    for key in same:
        require(fp[key] == old[key], "DET-06 drift: " + key)
    require(all(fp["toleranceSources"][k] == h for k, h in old["toleranceSources"].items()), "Tolerance drift")
    require(digest({**schedule(), "experiment": read(PREVIOUS)["id"]}) == old["schedule"], "Schedule drift")
    changed = [k for k, h in old["sourceAndTools"].items() if fp["sourceAndTools"].get(k) != h]
    require(changed == ["src/ml/detection/head.ts"], "Unexpected historical source change")
    different = {k: {"det06": v, "det07": fp["environment"][k]}
                 for k, v in old["environment"].items() if fp["environment"][k] != v}
    return dict(registrationSha256=sha(PREVIOUS), sameFields=list(same), identicalAssets=len(old["assets"]),
                sameScheduleExceptExperimentId=True, unchangedToleranceSources=len(old["toleranceSources"]),
                unchangedSources=len(old["sourceAndTools"])-len(changed), changedSharedSources=changed,
                addedSources=sorted(fp["sourceAndTools"].keys()-old["sourceAndTools"].keys()),
                environmentDifferences=different, chromiumSame=old["chromium"] == fp["chromium"],
                changes=["experiment ID, base, implementation, plan and recipe metadata",
                         "DET-07 only: detached negative VFL weights and their audit",
                         "isolated controller, browser bundle, storage and work interval",
                         "preflight sends training teachers only, no model or images"])


def fingerprint(commit):
    recipe = validate_assets()
    require(shutil.disk_usage(STORE).free >= 2*1024**3 and shutil.which("strace"), "Storage or tracer")
    require(command("git", "merge-base", BASE, commit) == BASE, "Comparison base")
    env = versions()
    env.update(torchCpuCapability=torch.backends.cpu.get_cpu_capability(),
               strace=command("strace", "--version").splitlines()[0])
    require(all(os.environ.get(k) == "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")), "Offline loaders")
    browser = json.loads(command("node", "scripts/det07_browser.mjs", "--check"))
    require(browser.pop("targetCounts") == [count(i) for i in TRAIN] and browser["preflightGets"] == 2,
            "DET-01 preflight")
    fp = dict(implementation=commit, base=BASE, plan=sha(DOCUMENT), sourceAndTools=source_hashes(),
              recipe=sha(ASSETS / "recipe.json"), checkpoint=recipe["checkpoint"], revision=d.SOURCE_REVISION,
              provenance={n: h for n, (_, h, _) in d.DOCUMENTS.items()}, assets=recipe["files"],
              parameters=recipe["parameters"], frozenState=recipe["frozenState"], projection=recipe["projection"],
              lqe=recipe["frozenLqe"], toleranceSources=SOURCES, outputTolerance=digest(K1["outputTolerance"]),
              split=digest([TRAIN, EVAL]), order=digest(ORDER), controls=digest(CONTROLS), schedule=digest(schedule()),
              targetCounts=[count(i) for i in ALL], browserTeacherIds=TRAIN, environment=env,
              dependencies=dependencies(env), **browser)
    fp["det06Comparison"] = comparison(fp)
    return fp


def verify_tree(head, number):
    require(number > 38 and not command("git", "status", "--porcelain")
            and command("git", "branch", "--show-current") == BRANCH, "Clean dedicated worktree and new PR required")
    require(command("git", "rev-parse", "@{upstream}") == head == command("git", "rev-parse", "HEAD")
            and command("git", "rev-parse", "origin/main") == BASE, "Tracking mismatch")
    expected = {"refs/heads/main": BASE, "refs/heads/"+BRANCH: head, f"refs/pull/{number}/head": head}
    refs = dict(line.split()[::-1] for line in command("git", "ls-remote", "origin", *expected).splitlines())
    require(refs == expected, "Remote main, branch or PR moved")
    remaining(time.time())


def register(head, number):
    require(not LOCAL.exists() and not REGISTRATION.exists() and not RUN.exists(), "Already registered or consumed")
    fp = fingerprint(head)
    verify_tree(head, number)
    registration = dict(id=ID, schemaVersion=1, pr=URL+str(number), registeredAt=utc(), workStartedAt=STARTED,
                        workSecondsAtRegistration=round(time.time()-START, 3), attemptsBefore={"native": 0, "browser": 0},
                        retries=0, budget=BUDGET, fingerprint=fp, detectorQualification="FAIL", releaseReady=False)
    with LOCAL.open("x") as stream:
        json.dump(registration, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print("Registration only:", sha(LOCAL))


def verify_registration(head, number):
    require(not RUN.exists(), "Exclusive location already used")
    implementation = command("git", "rev-parse", "HEAD^")
    require(command("git", "diff", "--name-status", implementation, head) ==
            "A\t"+str(REGISTRATION.relative_to(ROOT)), "Expected exactly the registration addition")
    reg = read(REGISTRATION)
    require(sha(REGISTRATION) == sha(LOCAL) and reg["id"] == ID and reg["workStartedAt"] == STARTED
            and reg["pr"] == URL+str(number) and reg["attemptsBefore"] == {"native": 0, "browser": 0}
            and reg["budget"] == BUDGET and reg["retries"] == 0 and reg["fingerprint"] == fingerprint(implementation),
            "Registration drift")
    verify_tree(head, number)
    return reg
