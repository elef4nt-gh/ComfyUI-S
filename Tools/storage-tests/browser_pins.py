"""Check read-only pinned media in disposable folders and an isolated preference domain."""
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import tempfile
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen
import uuid

from image_links import BASE, PORT, ROOT, load, post, server

pin = "pin-0000111122223333"
domain = "test.pins." + uuid.uuid4().hex

def rejected(fn):
    try:
        fn()
    except HTTPError as error:
        assert error.code in (400, 403, 404), error
    else:
        raise AssertionError("Expected an unavailable or read-only file")

def check(get):
    page = get("sdmlx/image-browser?" + urlencode(dict(type=pin, subfolder="Album")))
    name = "test.png"
    value = f"@{pin}/Album/{name}"
    assert page["images"][-1]["value"] == value
    focused = get("sdmlx/image-browser?" + urlencode(dict(type=pin, subfolder="Album", limit=1, focus="Album/test.png")))
    assert focused["offset"] == 1 and focused["images"][0]["value"] == value
    assert get(f"sdmlx/prompt-browser?library={pin}&file=Album/test.txt")["text"] == "sample"
    def view(**options):
        with urlopen(BASE + "view?" + urlencode(dict(type="input", **options))) as r:
            return r.read()
    assert view(filename=value) == view(filename=name, subfolder=f"@{pin}/Album")
    assert view(filename=value).startswith(b"\x89PNG")
    rejected(lambda: view(filename=f"@{pin}/Album/test.txt"))
    rejected(lambda: view(filename=f"@{pin}/../outside.png"))
    rejected(lambda: get("sdmlx/image-browser?type=pin-1111222233334444"))
    rejected(lambda: post("sdmlx/image-browser/trash", dict(type=pin, subfolder="Album", filename=name)))
    rejected(lambda: post("sdmlx/prompt-browser/trash", dict(library=pin, path="Album/test.txt")))
    load(get, "LoadImage", value)
    load(get, "SDMLX_LoadImageScale", value, original_size=True, scale_to_mp=0.1)
    load(get, "SDMLX_LoadImageAdvanced", value, scale_mode="original",
         upscale_method="lanczos", mask_method="nearest-exact", megapixels=1.0, max_side=1024,
         allow_upscale=False, width=1024, height=1024, scale_by=1.0, multiple=1)
    return value

with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    for sub in ("app", "models", "library/Album", "input", "output", "data", "temp/previews"):
        (tmp / sub).mkdir(parents=True)
    os.environ["COMFYSWIFT_APP_DATA"] = str(tmp / "app")
    for dest in ("library/Album/test.png", "library/Album/first.png", "outside.png"):
        shutil.copyfile(ROOT / "Resources/sdmlx-templates/input/cat-small.png", tmp / dest)
    (tmp / "library/Album/test.txt").write_text("sample")
    settings = dict(pinnedBrowserFolders=[dict(id=pin, path=str(tmp / "library"))])
    subprocess.run(["defaults", "import", domain, "-"], input=plistlib.dumps(settings), check=True)
    try:
        with server(tmp, port=PORT, preferences=domain) as get:
            before = set((tmp / "input").rglob("*"))
            value = check(get)
            assert before == set((tmp / "input").rglob("*"))
            subprocess.run(["defaults", "delete", domain, "pinnedBrowserFolders"], check=True)
            rejected(lambda: get(f"sdmlx/image-browser?type={pin}"))
            rejected(lambda: urlopen(BASE + "view?" + urlencode(dict(type="input",filename=value))))
            assert (tmp / "library/Album/test.png").is_file()
            assert (tmp / "library/Album/test.txt").read_text() == "sample"
    finally:
        subprocess.run(["defaults", "delete", domain], stderr=subprocess.DEVNULL)
print("PASS pinned reads, prompts, previews, three loaders, removal and file protection")
