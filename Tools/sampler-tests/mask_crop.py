"""Run after make-app.sh with Pillow. Check all six Mask Crop outputs without loading a model."""
from pathlib import Path
import sys
import tempfile

from PIL import Image

tools = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(tools / "model-catalog"), str(tools / "nodebench")]
from test_detection import server
from nodebench import run

PORT = 18266


def node(kind, **args):
    return dict(class_type=kind, inputs=args)


def check(root, mode, case):
    painted = case == "painted"
    args = dict(image=["1", 0], mode=mode, fill_color="#ff0000", padding=2,
                blur=17 if case == "placeholder" else 0)
    graph = {
        "1": node("EmptyImage", width=128, height=96, batch_size=2, color=0x336699),
        "2": node("SolidMask", width=128, height=96, value=0.0),
        "3": node("SolidMask", width=64, height=64, value=0.0),
        "4": node("SolidMask", width=24, height=16, value=0.5),
        "5": node("MaskComposite", destination=["2", 0], source=["4", 0], x=32, y=18, operation="add"),
        "6": node("SDMLX_MaskCrop", **args),
        "7": node("MaskToImage", mask=["6", 1]),
    }
    if case != "missing":
        graph["6"]["inputs"]["mask"] = [dict(empty="2", placeholder="3", painted="5")[case], 0]
    for key, source in [("8", "6"), ("9", "7")]:
        graph[key] = node("SaveImage", images=[source, 0], filename_prefix=case + key)
    for i in range(4):
        graph[str(10 + i)] = node("easy showAnything", anything=["6", 2 + i])
    status, error, outputs = run(graph, PORT, timeout=30)
    assert status == "success", (mode, case, status, error)
    bounds = [int(outputs[str(10 + i)]["text"][0]) for i in range(4)]
    assert bounds == ([30, 16, 28, 20] if painted else [0, 0, 128, 96]), bounds
    for key in ("8", "9"):
        files = outputs[key]["images"]
        assert len(files) == 2, files
        for file in files:
            with Image.open(root / "output" / file.get("subfolder", "") / file["filename"]) as image:
                assert image.size == tuple(bounds[2:])
                rgb = image.convert("RGB")
                if not painted:
                    expected = (51, 102, 153) if key == "8" else (0, 0, 0)
                    assert rgb.getextrema() == tuple((v, v) for v in expected), rgb.getextrema()
                elif key == "9":
                    assert rgb.getpixel((0, 0)) == (0, 0, 0)
                    assert rgb.getpixel((2, 2))[0] in (127, 128)
                else:
                    assert rgb.getpixel((0, 0)) == ((255, 0, 0) if mode == "mask only" else (51, 102, 153))
    print("PASS", mode, case, bounds)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with server(root, port=PORT) as get:
            inputs = get("object_info/SDMLX_MaskCrop")["SDMLX_MaskCrop"]["input"]
            assert "mask" not in inputs["required"] and inputs["optional"]["mask"][0] == "MASK"
            for mode in ("bounding box", "mask only"):
                for case in ("missing", "empty", "placeholder", "painted"):
                    check(root, mode, case)
