"""DET-06. Read the signed-off table itself. No model imports or execution."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/verification"
STEM = "2026-12-31-det06"
REGISTRATION = DOCS / (STEM + "-registration.json")
STORE = ROOT / "artifacts/det06"
ASSETS = STORE / "assets"
RUN = STORE / "run"
ID = "det06-k1-paired-v1"
BASE = "bc65095023d13b874be41db071dd979d7a142ac9"
STARTED = "2026-12-31T02:26:25Z"
START = dt.datetime.fromisoformat(STARTED).timestamp()
DOCUMENT = DOCS / (STEM + "-plan.md")
OLD_REG = DOCS / "2026-12-31-det05-registration.json"
SOURCES = {
    str(DOCUMENT.relative_to(ROOT)): "3adf3580b78af95e217ffa97d16a48b9c9840515bbc72f9d4c0e98acd6882498",
    str(OLD_REG.relative_to(ROOT)): "f591f795647434cba887a34207a7222057f49dd9de16b5cc7c19112805d2fdca",
    "docs/decisions/0009-bounded-k1-detection.md": "2790fbf2507e8087cdbad70620215bc9db5b3908cd50f8dfd0e7f79cf0fd0788",
    "tests/fixtures/det05-plan.json": "e2a1b145da7211d7e94e99d2e4cc8455ccb08f1424e2283d7b1a91dbe9efdb12",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def write(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(encode(obj) + "\n", encoding="utf-8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


# Inherit only the immutable K=1 interface, optimization and comparison rules.
# The eight old images, 16-step schedule and four-object verdict are never used.
K1 = read(ROOT / "tests/fixtures/det05-plan.json")
SOURCES.update(K1["evidence"])
BUDGET = K1["budget"]
STOP = START + 60 * (BUDGET["workMinutes"] - BUDGET["reservedMinutes"])
TRAIN = list(range(32))
EVAL = list(range(32, 48))
ALL = TRAIN + EVAL
ORDER = [4 * ((i + 3*k + 2*e) % 8) + (k + e) % 4
         for e in range(4) for i in range(8) for k in range(4)]
CONTROLS = [(step, image) for step in (0, 64, 128) for image in (8, 11)]
VARIANTS = ("PP", "PN", "NP", "NN")


def scenes():
    table = []
    for line in DOCUMENT.read_text(encoding="utf-8").splitlines():
        if not re.match(r"^\| \d+ \| (学習|未使用評価) \|", line):
            continue
        g, split, rgb, left, right, kinds = (s.strip() for s in line.split("|")[1:-1])
        require(int(g) == len(table) and split == ("学習" if int(g) < 8 else "未使用評価"), "Group order")
        bg = list(map(int, rgb.split(",")))
        require(len(bg) == 3 and all(0 <= x <= 255 for x in bg), "RGB")
        slots = []
        for side, (field, kind) in enumerate(zip((left, right), kinds.split(), strict=True)):
            x, y, s = map(int, field.split(","))
            require(160*side <= x < x+s <= 160*(side+1) and 0 <= y < y+s <= 240
                    and s in (48, 56, 64, 72) and kind in ("B", "T", "–"), "Tile bounds or label")
            slots.append((x, y, s, kind))
        table.append((bg, slots))
    require(len(table) == 12 and len({tuple(bg) for bg, _ in table}) == 12, "Independent scenes")
    return table


SCENES = scenes()


def layout(i):
    require(i in ALL, "Unexpected image")
    g, v = divmod(i, 4)
    bg, slots = SCENES[g]
    return bg, [(x, y, s, "P" if role == "P" else kind)
                for (x, y, s, kind), role in zip(slots, VARIANTS[v], strict=True)]


def annotations(i):
    """The learner receives the first object only. Negative rectangles stay with the judge."""
    _, slots = layout(i)
    labels, boxes, regions = [], [], []
    for x, y, s, kind in slots:
        if kind == "–":
            continue
        if kind == "P":
            labels.append(0)
            boxes.extend([(x + s/2)/320, (y + s/2)/240, s/320, s/240])
        regions.append({"kind": kind, "xyxy": [x, y, x+s, y+s]})
    return {"classIds": K1["classIds"], "review": "complete" if labels else "empty",
            "targets": {"labels": labels, "boxes": boxes}}, regions


def count(i):
    return len(annotations(i)[0]["targets"]["labels"])


def groups(ids):
    require(ids == TRAIN or ids == EVAL, "Must judge an entire split")
    return [ids[j:j+4] for j in range(0, len(ids), 4)]


def gates(ids, counts, baseline=None):
    """IDs are supplied by the locked split, never by the available predictions."""
    blocks = groups(ids)
    require(set(counts) == set(ids), "Missing or extra images")
    total = sum(count(i) for i in ids)
    for i, row in counts.items():
        require(all(type(row[k]) is int and row[k] >= 0 for k in ("tp", "fp", "fn", "pairs", "confusers"))
                and row["tp"] + row["fn"] == count(i) and row["confusers"] <= row["fp"]
                and row["tp"] <= row["pairs"] <= count(i), "Invalid image counts")
    sums = {k: sum(counts[i][k] for i in ids) for k in ("tp", "fp", "fn", "pairs")}
    coverage = sums["pairs"] * 4 >= total * 3 and all(counts[pp]["pairs"] == 2 for pp, *_ in blocks)
    rules = {
        "recall": sums["tp"] * 4 >= total * 3 and sums["fn"] * 4 <= total,
        "fp": sums["fp"] * 4 <= total,
        "both": all(counts[pp]["tp"] == 2 for pp, *_ in blocks),
        "empty": all(counts[nn]["fp"] == 0 for *_, nn in blocks),
        "mixed": all(counts[pn]["tp"] + counts[np_]["tp"] >= 1 for _, pn, np_, _ in blocks),
        "confusers": all(counts[i]["confusers"] == 0 for _, pn, np_, _ in blocks for i in (pn, np_)),
    }
    if ids == EVAL and baseline is not None:
        rules["fewerErrors"] = sums["fn"] + sums["fp"] < baseline["fn"] + baseline["fp"]
    return {**sums, "objects": total, "coverage": coverage, "criteria": rules, "meetsCounts": all(rules.values())}


def evaluation_passed(quality):
    """Mandatory for both paths before any export. AP cannot rescue a detection failure."""
    require(set(quality) == {"native", "browser"}, "Incomplete evaluation")
    return {
        "detection": all(row["final"]["meetsCounts"] and row["final"]["criteria"].get("fewerErrors") is True
                         for row in quality.values()),
        "apDrop": all(row["initial"]["ap50"] - row["final"]["ap50"] <= K1["criteria"]["maxAPDrop"]
                      for row in quality.values()),
        "apGap": all(abs(quality["native"][phase]["ap50"] - quality["browser"][phase]["ap50"])
                     <= K1["criteria"]["maxAPGap"] for phase in ("initial", "final")),
    }


# Only a completed, passing prerequisite can release the next stage. None means not attempted.
STAGES = ("initial", "nativeTrain", "browserTrain", "evaluation", "portable")


def record_gate(report, stage, passed):
    index = STAGES.index(stage)
    states = report["gates"]
    require(type(passed) is bool and states[stage] is None and all(states[key] is True for key in STAGES[:index])
            and all(states[key] is None for key in STAGES[index+1:]), "Invalid or repeated stage")
    states[stage] = passed
    return passed
