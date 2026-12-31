"""Build the two K=1 graphs on fixture_input(0) only; never infer on a paired scene."""
from contextlib import contextmanager
import sys
import time

import numpy as np
from PIL import Image
import torch

import det05_assets as k1
from det06_plan import (ALL, ASSETS, BASE, CONTROLS, DOCUMENT, EVAL, ID, K1, OLD_REG, ORDER, REGISTRATION,
                        ROOT, RUN, SOURCES, START, STOP, TRAIN, annotations, digest, layout, read, require, sha, write)
import generate_detector_training_reference as ref
import prepare_detector as d

SIZE = (320, 240)
FILES = {f"{i}.{ext}" for i in ALL for ext in ("json", "f32", "png")}
FILES.update({"head.json", "complete.onnx", "prefix.onnx", "regions.json"})


@contextmanager
def graph_directory():
    # The hash-pinned K=1 graph converter and tensor capture helper use a module
    # path. Limit this redirection to our single-threaded, private controller.
    original = k1.ASSETS
    try:
        k1.ASSETS = ASSETS
        yield
    finally:
        k1.ASSETS = original


def generate(i):
    background, slots = layout(i)
    rgb = np.full((240, 320, 3), background, dtype=np.uint8)
    for x, y, s, kind in slots:
        if kind == "–":
            continue
        tile = rgb[y:y+s, x:x+s]
        tile[:] = (32, 64, 224) if kind == "B" else (224, 32, 32)
        center = s//2 - 4
        top = 0 if kind == "T" else center
        tile[:, center:center+8] = 255
        tile[top:top+8] = 255
    return rgb


def check_pixels(i, png):
    background, slots = layout(i)
    with Image.open(png) as im:
        require(im.format == "PNG" and im.mode == "RGB" and im.size == SIZE and not im.info, "PNG metadata")
        pixels = np.asarray(im)
    y, x = np.indices((240, 320))
    mask = np.zeros(y.shape, dtype=bool)
    for left, top, s, kind in slots:
        if kind == "–":
            continue
        inside = (x >= left) & (x < left+s) & (y >= top) & (y < top+s)
        vertical = (x >= left+s//2-4) & (x < left+s//2+4)
        start = top if kind == "T" else top+s//2-4
        white = inside & (vertical | ((y >= start) & (y < start+8)))
        color = [32, 64, 224] if kind == "B" else [224, 32, 32]
        require(white.sum() == 16*s - 64 and np.all(pixels[white] == 255)
                and np.all(pixels[inside & ~white] == color) and not np.any(mask & inside), "Tile")
        mask |= inside
    require(np.all(pixels[~mask] == background), "Background")


def prepare_images():
    sys.path.insert(0, str(ROOT / "public/kit"))
    from detect import preprocess_image

    regions = {}
    for i in ALL:
        path = ASSETS / f"{i}.png"
        Image.fromarray(generate(i)).save(path)
        check_pixels(i, path)
        x, size = preprocess_image(path)
        require(size == SIZE and x.dtype == "<f4" and list(x.shape) == k1.INPUT
                and np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1, "Preprocessed input")
        x.tofile(ASSETS / f"{i}.f32")
        targets, regions[str(i)] = annotations(i)
        write(ASSETS / f"{i}.json", targets)
    write(ASSETS / "regions.json", regions)


def verify_sources():
    for path, expected in SOURCES.items():
        require(sha(ROOT / path) == expected, path)
    k1.check_sources()
    require(K1["checkpoint"] == d.SOURCE_SHA256 and K1["classIds"] == ["red-cross-tile"], "K=1 source")


def check_distinct(files):
    old = read(OLD_REG)["fingerprint"]["assets"]
    for ext in ("png", "f32"):
        current = {files[f"{i}.{ext}"] for i in ALL}
        previous = {old[f"{i}.{ext}"] for i in range(8)}
        require(len(current) == len(ALL) and not current.intersection(previous), "Duplicate or old input")


def file_hashes():
    return {name: sha(ASSETS / name) for name in sorted(FILES)}


def schedule():
    return dict(experiment=ID, train=TRAIN, evaluation=EVAL, order=ORDER, controls=[list(c) for c in CONTROLS],
                optimizer=K1["optimizer"], classIds=K1["classIds"], seed=K1["seed"],
                top=K1["criteria"]["top"], score=K1["criteria"]["score"])


def validate_assets():
    verify_sources()
    require({p.name for p in ASSETS.iterdir()} == FILES | {"recipe.json"}, "Asset set")
    recipe = read(ASSETS / "recipe.json")
    require(recipe["files"] == file_hashes() and recipe["schedule"] == schedule()
            and recipe["base"] == BASE and recipe["plan"] == sha(DOCUMENT)
            and recipe["checkpoint"] == d.SOURCE_SHA256 and recipe["id"] == K1["id"]
            and recipe["classes"] == 1 and recipe["classIds"] == K1["classIds"], "Recipe drift")
    check_distinct(recipe["files"])
    regions = read(ASSETS / "regions.json")
    for i in ALL:
        require((read(ASSETS / f"{i}.json"), regions[str(i)]) == annotations(i), "Targets or regions")
    require([p["parameter"] for p in recipe["parameters"]] == ref.TRAINABLE and
            [p["origin"] for p in recipe["parameters"]] == ["checkpoint"]*6 + ["new"]*2, "Bindings")
    return recipe


def main():
    require(START <= time.time() < STOP and not REGISTRATION.exists() and not RUN.exists(), "Closed preparation")
    verify_sources()
    ASSETS.mkdir(parents=True, exist_ok=False)
    prepare_images()
    check_distinct({f.name: sha(f) for f in ASSETS.iterdir()})
    base, _, aliases = d.load_source_model(k1.SOURCE)
    config = k1.customize(base, aliases)
    # Calls only the graph component; no previous experiment entry point is used.
    with graph_directory():
        bindings = k1.graph_assets(base, aliases)
    weights = {n: ref.serial(base.state_dict()[n]) for n in k1.PARAMS}
    write(ASSETS / "head.json", {"config": config, "weights": weights})
    recipe = dict(schemaVersion=1, id=K1["id"], classes=1, classIds=K1["classIds"],
                  input=dict(name="images", shape=k1.INPUT), parameters=bindings, checkpoint=K1["checkpoint"],
                  outputs=[dict(name=n, shape=k1.OUTPUTS[n]) for n in ("logits", "boxes")],
                  preprocessing="kit-rgb-white-halfpixel-640-v1", base=BASE, plan=sha(DOCUMENT),
                  schedule=schedule(), frozenState=k1.state_digest(base, aliases, ref.TRAINABLE),
                  projection=d.tensor_sha256(np.array(config["projection"], dtype="<f4")),
                  frozenLqe={n: d.tensor_sha256(base.state_dict()[n]) for n in ref.FROZEN},
                  files=file_hashes())
    write(ASSETS / "recipe.json", recipe)
    validate_assets()
    print("DET-06 recipe", sha(ASSETS / "recipe.json"), "schedule", digest(schedule()), flush=True)


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    main()
