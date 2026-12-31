"""Build the isolated K=1 recipe. No forward pass on any experiment image."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image
from transformers.models.d_fine.modeling_d_fine import weighting_function

import generate_detector_training_reference as ref
import prepare_detector as d

ROOT = d.ROOT
STORE = ROOT / "artifacts/det05"
ASSETS = STORE / "assets"
SOURCE = ROOT / "artifacts/p1b/detector-assets/source"
PLAN_FILE = ROOT / "tests/fixtures/det05-plan.json"
PLAN_HASH = "e2a1b145da7211d7e94e99d2e4cc8455ccb08f1424e2283d7b1a91dbe9efdb12"
PLAN = json.loads(PLAN_FILE.read_text())
OUTPUTS = {**d.OUTPUT_SHAPES, "logits": [1, 300, 1]}
FEATURES = list(OUTPUTS)[2:]
PARAMS = ref.TRAINABLE + ref.FROZEN
INPUT = [1, 3, 640, 640]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data):
    return hashlib.sha256(encode(data).encode()).hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(encode(data) + "\n")
    tmp.replace(path)


def check_sources():
    require(sys.byteorder == "little" and d.sha256_file(PLAN_FILE) == PLAN_HASH, "Plan or endianness")
    for name, sha in PLAN["evidence"].items():
        require(d.sha256_file(ROOT / name) == sha, name)
    require(PLAN["checkpoint"] == d.SOURCE_SHA256, "Checkpoint")
    for name, (_, sha, size) in {**d.DOCUMENTS, "model.safetensors": (
            d.SOURCE_URL, d.SOURCE_SHA256, d.SOURCE_BYTES)}.items():
        path = SOURCE / name
        require(path.stat().st_size == size and d.sha256_file(path) == sha, name)


def make_input(i):
    from detect import preprocess_image

    pixels = np.full((240, 320, 3), [32 + i, 40, 48], dtype=np.uint8)
    boxes = []
    for j in range(2):
        r = PLAN["seed"] + 37 * i + 53 * j
        s = 48 + 8 * (i % 4) + 4 * (i // 4)
        x, y = 16 + 160 * j + (7 * r) % 48, 16 + (11 * r) % 136
        positive = j in PLAN["positiveSlots"][i]
        tile = pixels[y:y + s, x:x + s]
        require(tile.shape == (s, s, 3), "Tile bounds")
        tile[:] = (224, 32, 32) if positive else (32, 64, 224)
        tile[s // 2 - 4:s // 2 + 4, :] = 255
        tile[:, s // 2 - 4:s // 2 + 4] = 255
        if positive:
            boxes.extend([(x + s / 2) / 320, (y + s / 2) / 240, s / 320, s / 240])
    png = ASSETS / f"{i}.png"
    Image.fromarray(pixels).save(png)
    with Image.open(png) as image:
        require(image.mode == "RGB" and not image.info and np.array_equal(pixels, image), "RGB PNG")
    array, size = preprocess_image(png)
    require(size == (320, 240) and list(array.shape) == INPUT and array.dtype == "<f4"
            and np.isfinite(array).all(), "Preprocessing")
    array.tofile(ASSETS / f"{i}.f32")
    write(ASSETS / f"{i}.json", {"classIds": PLAN["classIds"], "review": "complete" if boxes else "empty",
                                "targets": {"boxes": boxes, "labels": [0] * (len(boxes) // 4)}})


def state_digest(base, aliases, excluded=()):
    state = base.state_dict()
    require(base.class_embed is base.model.decoder.class_embed and base.bbox_embed is base.model.decoder.bbox_embed
            and base.config.num_labels == 80 and not any(m.training for m in base.modules()), "Shared eval heads")
    require(all(state[name].data_ptr() == state[source].data_ptr() for name, source in aliases.items()), "Aliases")
    return digest({k: [str(t.dtype), list(t.shape), d.tensor_sha256(t)] for k, t in state.items()
                   if aliases.get(k, k) not in excluded})


def customize(base, aliases):
    before = state_digest(base, aliases, ref.TRAINABLE[-2:])
    layer = torch.nn.Linear(128, 1, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        rng = torch.Generator(device="cpu").manual_seed(PLAN["seed"])
        torch.nn.init.xavier_uniform_(layer.weight, gain=1, generator=rng)
        layer.bias.fill_(math.log(1 / 80))
    base.class_embed[2] = layer.requires_grad_(False).eval()
    require(state_digest(base, aliases, ref.TRAINABLE[-2:]) == before, "Changed pretrained state")
    projection = weighting_function(base.config.max_num_bins, base.model.decoder.up, base.model.decoder.reg_scale)
    config = dict(queries=300, classes=1, hiddenSize=128, bins=33, regScale=base.model.decoder.reg_scale.item(),
                  projection=projection.tolist(), topK=4)
    require(projection.shape == (33,) and projection.dtype == torch.float32 and config["regScale"] == 4, "Projection")
    return config


def session(path, names):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    model = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    for actual, expected in [(model.get_inputs(), {"images": INPUT}),
                             (model.get_outputs(), {n: OUTPUTS[n] for n in names})]:
        require([(a.name, a.shape, a.type) for a in actual] ==
                [(n, s, "tensor(float)") for n, s in expected.items()], "ORT static interface")
    return model


def graph_assets(base, aliases):
    wrapper = d.export_wrapper(base)
    tmp = ASSETS / "conversion.onnx"
    with torch.inference_mode():
        sample = torch.from_numpy(d.fixture_input())
        observed = {n: list(t.shape) for n, t in zip(OUTPUTS, wrapper(sample), strict=True)}
        require(observed == OUTPUTS, "Trace interface")
        torch.onnx.export(wrapper, sample, str(tmp), input_names=["images"], output_names=list(OUTPUTS),
                          opset_version=17, dynamo=False, do_constant_folding=False,
                          keep_initializers_as_inputs=False, export_params=True, external_data=False)
    model = onnx.load(tmp, load_external_data=False)
    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True, data_prop=True)
    d.bind_output_shapes(model, observed)
    d.canonicalize_fp32_constants(model)
    d.tensor_inventory(model)
    extract = onnx.utils.Extractor(model)
    tmp.unlink()
    state = base.state_dict()
    mappings = []
    for name, outputs in [("complete", ["logits", "boxes"]), ("prefix", FEATURES)]:
        graph = extract.extract_model(["images"], outputs)
        require([(o.domain, o.version) for o in graph.opset_import] == [("", 17)], "Opset")
        onnx.checker.check_model(graph, full_check=True)
        d.tensor_inventory(graph)
        path = ASSETS / f"{name}.onnx"
        onnx.save(graph, path)
        session(path, outputs)  # interface only
        mapped = d.map_parameters(graph, state)
        for key in ref.TRAINABLE:
            matches = [m["initializerName"] for m in mapped
                       if aliases.get(m["sourceKey"], m["sourceKey"]) == key]
            sha = d.tensor_sha256(state[key])
            same_bytes = [t.name for t in graph.graph.initializer
                          if d.tensor_sha256(onnx.numpy_helper.to_array(t)) == sha]
            require(matches == same_bytes, f"Ambiguous initializer {key}")
            if name == "prefix":
                require(not matches, f"Trainable prefix tensor {key}")
                continue
            require(matches and all(any(i in node.input for node in graph.graph.node) for i in matches), key)
            mappings.append(dict(parameter=key, initializers=matches, shape=list(state[key].shape),
                                 aliases=[k for k, source in aliases.items() if source == key],
                                 dtype="float32", sha256=sha,
                                 origin="new" if key in ref.TRAINABLE[-2:] else "checkpoint"))
    return mappings


def prepare():
    check_sources()
    require(not (STORE / "run").exists(), "Attempt already reserved")
    ASSETS.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT / "public/kit"))
    for i in range(8):
        make_input(i)
    for ext in ("png", "f32"):
        require(len({d.sha256_file(ASSETS / f"{i}.{ext}") for i in range(8)}) == 8, "Duplicate inputs")
    base, _, aliases = d.load_source_model(SOURCE)
    config = customize(base, aliases)
    params = graph_assets(base, aliases)
    weights = {n: ref.serial(base.state_dict()[n]) for n in PARAMS}
    write(ASSETS / "head.json", {"config": config, "weights": weights})
    recipe = dict(schemaVersion=1, id=PLAN["id"], classes=1, classIds=PLAN["classIds"],
                  input=dict(name="images", shape=INPUT), parameters=params, checkpoint=PLAN["checkpoint"],
                  outputs=[dict(name=n, shape=OUTPUTS[n]) for n in ("logits", "boxes")],
                  preprocessing="kit-rgb-white-halfpixel-640-v1", plan=PLAN_HASH,
                  frozenState=state_digest(base, aliases, ref.TRAINABLE),
                  projection=d.tensor_sha256(np.array(config["projection"], dtype="<f4")),
                  frozenLqe={n: d.tensor_sha256(base.state_dict()[n]) for n in ref.FROZEN},
                  code={n: d.sha256_file(ROOT / n) for n in ["public/kit/detect.py", "scripts/prepare_detector.py",
                        "scripts/det05_assets.py", "scripts/generate_detector_training_reference.py"]},
                  files={p.name: d.sha256_file(p) for p in ASSETS.iterdir()})
    write(ASSETS / "recipe.json", recipe)
    print("K=1 recipe SHA-256", d.sha256_file(ASSETS / "recipe.json"))


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    prepare()
