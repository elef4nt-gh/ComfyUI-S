"""Integration check for both text generators on a Mac with room for Qwen 4 and Krea 2.
Pass a model root, a unique substring of each model name and an input image.
The server uses a temporary data directory and never changes app preferences.
"""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.request import Request, urlopen

from llm_loader import GEN, LOADER, server

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nodebench"))
from nodebench import run

PORT = 18263


def post(path, **body):
    request = Request(f"http://127.0.0.1:{PORT}/api/{path}", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=30) as reply:
        return json.load(reply)


def node(kind, **args):
    return dict(class_type=kind, inputs=args)


def check_graphics_memory():
    # A cache hit alone missed the 0.5.63 regression. macOS can compress the
    # entire retained model while the server still reports it as loaded.
    pid, = subprocess.check_output(
        ["pgrep", "-P", str(os.getpid()), "-x", "comfyui-s-server"], text=True).split()
    report = subprocess.check_output(["vmmap", "-summary", pid], text=True)
    row = next(line for line in report.splitlines() if line.startswith("IOAccelerator (graphics)"))
    # After the label, vmmap lists virtual, resident, dirty and swapped sizes.
    swapped = row.split(")", 1)[1].split()[3]
    number, unit = re.fullmatch(r"([0-9.]+)([KMGT]?)", swapped).groups()
    size = float(number) * 1024 ** " KMGT".index(unit or " ")
    print("Server graphics memory compressed or swapped:", swapped, flush=True)
    assert size < 1024**3, row


def exercise(root, get, args, kind, keep):
    info = get("object_info")

    def choice(cls, key, match):
        names = info[cls]["input"]["required"][key][0]
        found = [n for n in names if match in n]
        assert len(found) == 1, (cls, found)
        return found[0]

    ckpt = choice("SDMLX_CheckpointLoader", "ckpt_name", args.checkpoint)
    if kind == GEN:
        name = choice("SDMLX_CLIPLoader", "text_encoder_name", args.llm)
        loader = node("SDMLX_CLIPLoader", text_encoder_name=name, type="qwen21_pe_i2i")
    else:
        loader = node(LOADER, model_name=choice(LOADER, "model_name", args.llm))
    image_input = "image" if kind == GEN else "images.image1"
    graph = {
        "1": loader,
        "2": node("LoadImage", image=args.image.name),
        "3": node(kind, clip=["1", 0], max_length=args.tokens, sampling_mode="off", thinking=False,
                  use_default_template=True, **{image_input: ["2", 0]}),
        "4": node("easy showAnything", anything=["3", 0]),
        "5": node("SDMLX_CheckpointLoader", ckpt_name=ckpt, memory_assist="auto", source_contract="auto"),
        "6": node("SDMLX_CLIPTextEncode", mlx_clip=["5", 1], text=["3", 0]),
        "7": node("EmptyLatentImage", width=args.width, height=args.height, batch_size=1),
        "8": node("SDMLX_KSampler", sdmlx_model=["5", 0], mlx_vae=["5", 2], positive=["6", 0],
                  negative=["6", 0], latent_image=["7", 0], steps=args.steps, seed=12842, cfg=1., sampler_name="euler",
                  scheduler="simple", denoise=1., force_no_cfg=False, speed_patch="None", patch_strength=1.,
                  spectrum_acceleration="off", preview=False),
        "9": node("SaveImage", images=["8", 0], filename_prefix="residency"),
    }
    inputs = graph["3"]["inputs"]
    if keep or kind != GEN:  # Also check a legacy workflow with no switch.
        inputs["keep_model_loaded"] = keep
    post("comfyswift/memory", economical=not args.automatic)
    output = []
    for prompt in ("Describe this subject in one sentence.", "Describe the colors in this image."):
        inputs["prompt"] = prompt
        status, error, results = run(graph, PORT, timeout=180)
        assert status == "success", (status, error)
        assert results["9"]["images"] and results["4"]["text"][0].strip()
        output.append(results["4"]["text"][0])
        if keep and args.check_metal:
            time.sleep(6)
            check_graphics_memory()
    log = (root/"server.log").read_text()
    print(kind, keep, flush=True)
    for line in log.splitlines():
        if any(m in line for m in ("generator", "Releasing image model", "Prompt executed", "Prompt enhancement", "Reusing loaded model", "MLX Metal")):
            print(line, flush=True)
    assert log.count("Prompt enhancement:") == 2
    assert ("Reusing loaded prompt generator" in log) == keep
    if keep:
        assert "Reusing loaded model · Krea" in log or "Releasing image model" in log
        assert "Unloaded prompt generator" not in log
        if args.check_metal:
            assert re.search(r"Metal residency budget · [1-9]", log), log[-1500:]
        if kind != GEN:
            post("free", unload_models=True)
            for _ in range(100):
                if "manual unload" in (root/"server.log").read_text():
                    break
                time.sleep(.1)
            else:
                raise AssertionError("Free did not unload the generator")
            if args.check_metal:
                assert "Metal residency budget · 0.0 GB" in (root/"server.log").read_text()
            return output
        # A change in retention alone must not regenerate an identical caption.
        inputs["keep_model_loaded"] = False
        assert run({k: graph[k] for k in ("1", "2", "3", "4")}, PORT, timeout=120)[0] == "success"
        log = (root/"server.log").read_text()
        assert "keep_model_loaded off" in log and log.count("Prompt enhancement:") == 2
        if args.check_metal:
            assert "Metal residency budget · 0.0 GB" in log
    else:
        assert "Unloaded prompt generator" in log
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--llm", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--automatic", action="store_true")
    parser.add_argument("--check-metal", action="store_true",
                        help="Check Metal residency with vmmap on a dedicated Mac with ample RAM (macOS 15+).")
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=24)
    args = parser.parse_args()
    for kind in (GEN, "TextGenerateV2"):
        outputs = []
        for keep in (False, True):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root/"input").mkdir()
                shutil.copyfile(args.image, root/"input"/args.image.name)
                with server(root, [args.models.resolve()], port=PORT) as get:
                    try:
                        outputs.append(exercise(root, get, args, kind, keep))
                    except Exception:
                        print((root/"server.log").read_text()[-2100:])
                        raise
        assert outputs[0] == outputs[1], "Different captions with retention enabled"
    print("Both loaders and generators passed.")


if __name__ == "__main__":
    main()
