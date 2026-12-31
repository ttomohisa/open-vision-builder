"""Prepare DET-07 assets. The only model input here is the K=1 converter's fixture_input(0)."""
from contextlib import contextmanager
import sys
import time

import numpy as np
from PIL import Image
import torch

import det05_assets as k1
from det06_assets import FILES, SIZE, check_distinct, check_pixels, generate
from det07_plan import (ALL, ASSETS, BASE, DOCUMENT, K1, PREVIOUS, REGISTRATION, ROOT, RUN, annotations,
                        check_sources, digest, read, remaining, require, schedule, sha, write)
import generate_detector_training_reference as ref
import prepare_detector as d


@contextmanager
def graph_directory():
    # Only the legacy K=1 graph builder and input capture use a module-level directory.
    original = k1.ASSETS
    try:
        k1.ASSETS = ASSETS
        yield
    finally:
        k1.ASSETS = original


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
                and np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1, "Preprocessing")
        x.tofile(ASSETS / f"{i}.f32")
        targets, regions[str(i)] = annotations(i)
        write(ASSETS / f"{i}.json", targets)
    write(ASSETS / "regions.json", regions)
    images = {p.name: sha(p) for p in ASSETS.iterdir()}
    check_distinct(images)
    previous = read(PREVIOUS)["fingerprint"]["assets"]
    require(len(images) == 145 and all(previous[k] == h for k, h in images.items()), "DET-06 image or teacher drift")


def file_hashes():
    return {name: sha(ASSETS / name) for name in sorted(FILES)}


def validate_assets():
    check_sources()
    k1.check_sources()
    require({p.name for p in ASSETS.iterdir()} == FILES | {"recipe.json"}, "Asset set")
    recipe = read(ASSETS / "recipe.json")
    previous = read(PREVIOUS)["fingerprint"]
    require(recipe["files"] == file_hashes() == previous["assets"] and recipe["schedule"] == schedule()
            and recipe["base"] == BASE and recipe["plan"] == sha(DOCUMENT)
            and recipe["checkpoint"] == d.SOURCE_SHA256 and recipe["id"] == K1["id"]
            and recipe["classes"] == 1 and recipe["classIds"] == K1["classIds"], "Recipe drift")
    check_distinct(recipe["files"])
    regions = read(ASSETS / "regions.json")
    for i in ALL:
        require((read(ASSETS / f"{i}.json"), regions[str(i)]) == annotations(i), "Targets or regions")
    for key in ("parameters", "checkpoint", "frozenState", "projection", "frozenLqe"):
        require(recipe[key] == previous["lqe" if key == "frozenLqe" else key], "DET-06 " + key)
    require([p["parameter"] for p in recipe["parameters"]] == ref.TRAINABLE and
            [p["origin"] for p in recipe["parameters"]] == ["checkpoint"]*6 + ["new"]*2, "Bindings")
    return recipe


def main():
    remaining(time.time())
    require(not REGISTRATION.exists() and not RUN.exists(), "Closed preparation")
    check_sources()
    k1.check_sources()
    ASSETS.mkdir(parents=True, exist_ok=False)
    prepare_images()
    base, _, aliases = d.load_source_model(k1.SOURCE)
    config = k1.customize(base, aliases)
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
    print("DET-07 recipe", sha(ASSETS / "recipe.json"), "schedule", digest(schedule()), flush=True)


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    main()
