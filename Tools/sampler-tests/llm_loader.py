"""Run after make-app.sh. With --models and --images FOX TRAM, also exercise real Qwen2-VL."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model-catalog"))
from test_detection import server, weights

LOADER = "SDMLX_LLMLoader"
GEN = "SDMLXTextGenerateQwen21"
PORT = 18238


def menu(get):
    info = get("object_info/" + LOADER)[LOADER]
    assert info["output"] == ["CLIP"] and list(info["input"]["required"]) == ["model_name"]
    for name in (GEN, "TextGenerateV2"):
        generator = get("object_info/" + name)[name]
        assert generator["input"]["required"]["clip"][0] == "CLIP"
        choice, meta = generator["input"]["optional"]["mtp"]
        assert meta["default"] == "auto"
        assert (meta["options"] if choice == "COMBO" else choice) == ["auto", "off", "2", "3", "4", "5"]
        kind, options = generator["input"]["optional"]["keep_model_loaded"]
        assert kind == "BOOLEAN" and options["default"] is False and options["advanced"] is True
        assert generator["input_order"]["optional"][-2:] == ["system_prompt", "keep_model_loaded"]
    return info["input"]["required"]["model_name"][0]


def run(get, name, generator=GEN, image=None, expect_error=None, sampling="off"):
    prompt = ("Describe what is visible in this image in English. Be specific and concise."
              if image else "Say hello in German.")
    graph = {
        "1": dict(class_type=LOADER, inputs=dict(model_name=name)),
        "2": dict(class_type=generator, inputs=dict(clip=["1", 0], prompt=prompt, max_length=100,
                  sampling_mode=sampling, thinking=False, use_default_template=True)),
        "3": dict(class_type="easy showAnything", inputs=dict(anything=["2", 0])),
    }
    if image:
        graph["4"] = dict(class_type="LoadImage", inputs=dict(image=image))
        args = graph["2"]["inputs"]
        if generator == GEN:
            args["image"] = ["4", 0]
        else:
            args["images.image1"] = ["4", 0]
    t = time.monotonic()
    try:
        req = Request(f"http://127.0.0.1:{PORT}/api/prompt", data=json.dumps(dict(prompt=graph)).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=30) as reply:
            job = json.load(reply)["prompt_id"]
    except HTTPError as err:
        raise AssertionError(err.read().decode()[:2000]) from err
    while time.monotonic() - t < 180:
        entry = get("history/" + job).get(job)
        if entry:
            if expect_error:
                assert expect_error in json.dumps(entry["status"]), str(entry["status"])[:1000]
                print("Correctly rejected:", expect_error)
                return
            assert entry["status"]["status_str"] == "success", str(entry["status"])[:1400]
            text = entry["outputs"]["3"]["text"][0]
            print(generator, image, round(time.monotonic()-t, 2), text, flush=True)
            assert text.strip()
            return text
        time.sleep(.1)
    raise TimeoutError(job)


def catalog(root):
    # A renamed single-file encoder inside a nested LLM folder, no filename hints.
    tensors = {"model.embed_tokens.weight": [1], "model.layers.34.mlp.down_proj.weight": [1],
               "model.layers.0.self_attn.q_norm.weight": [128], "model.layers.35.input_layernorm.weight": [2560]}
    weights(root/"models/LLM/sub/example.safetensors", tensors)
    weights(root/"models/LLM/other.safetensors", {"model.foo": [1]})
    weights(root/"models/text_encoders/folder/example2.safetensors", tensors)
    missing = root/"models/LLM/broken"
    missing.mkdir()
    (missing/"config.json").write_text('{"model_type":"qwen2_vl"}')
    weights(missing/"model.safetensors", tensors)
    with server(root, port=PORT) as get:
        names = menu(get)
        assert names == ["folder/example2.safetensors [Text · Thinking]", "sub/example.safetensors [Text · Thinking]"], names
        print("Catalog passed.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path)
    parser.add_argument("--images", nargs=2, type=Path)
    parser.add_argument("--match", default="Qwen2-VL-2B")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as td:
        catalog(Path(td))
    if args.models:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/"input").mkdir()
            for image in args.images or []:
                shutil.copyfile(image, root/"input"/image.name)
            with server(root, [args.models.resolve()], port=PORT) as get:
                names = menu(get)
                print(*names, sep="\n", flush=True)
                name = next(n for n in names if args.match in n)
                assert "Vision" in name
                run(get, name)
                if args.images:
                    fox, tram = args.images
                    a = run(get, name, GEN, fox.name)
                    b = run(get, name, "TextGenerateV2", tram.name)
                    assert "fox" in a.lower() and any(x in b.lower() for x in ["tram", "streetcar", "trolley"])
                    assert a == run(get, name, GEN, fox.name)
                    text_only = next((n for n in names if "[Text" in n and "Vision" not in n), None)
                    if text_only:
                        run(get, text_only, GEN, fox.name, expect_error="text only")


if __name__ == "__main__":
    main()
