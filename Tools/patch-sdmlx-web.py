#!/usr/bin/env python3
# Small fixes to the copied SDMLX Suite editor extensions (the Suite install itself stays untouched).
# usage: patch-sdmlx-web.py <app>/Contents/Resources/sdmlx-web
import os, sys
root = sys.argv[1]
# Only the Swift catalog resolves downloads. The Suite hook replaces missing
# adapter names with the first menu item on creation and again after 50 ms,
# losing the workflow's selection before the download or path lookup finishes.
legacy_downloads = os.path.join(root, "js", "sdmlx_model_downloads.js")
if os.path.isfile(legacy_downloads):
    os.remove(legacy_downloads)

patches = [
    # Multi LoRA: each of the 12 row <select>s held every LoRA file as <option> (thousands of elements). WebKit relayouts
    # them on every resize step (~9 fps). The list is shown with LiteGraph's ContextMenu anyway, so the select only
    # needs the current value.
    ("js/sdmlx_multi_lora.js",
     "const values = [...new Set([...widgetValues(backing), backing?.value].filter(v => v != null))];",
     "const values = [backing?.value ?? EMPTY_LORA_VALUE].filter(v => v != null);  // ComfyUI-S: current value only"),
    # LTX-2 Conditioning: 480p in "Video size presets" for quick previews (16:9 = 832 x 448 on the 64 grid)
    ("js/sdmlx_ltx2_size.js", "[720, 1080, 1440].map(", "[480, 720, 1080, 1440].map("),
    # Speed patch presets: the app's own web/speed_patch_presets.js handles every family and node (preset, nothing
    # locked). The Suite's Qwen/MOSS preset hook and its steps lock are switched off, so only one mechanism runs.
    # Supports both older Suite (SPEED_PRESET_NODES) and Suite 0.2 (hasQwen21Presets).
    ("js/sdmlx_ksampler.js", [
        ('const SPEED_PRESET_NODES = new Set(["SDMLX_KSampler", "SDMLX_InpaintDetailer"]);',
         'const SPEED_PRESET_NODES = new Set([]);  // ComfyUI-S: presets come from web/speed_patch_presets.js'),
        ('const hasQwen21Presets = node => QWEN21_PRESET_NODES.has(node?.comfyClass || node?.type);',
         'const hasQwen21Presets = node => false;  // ComfyUI-S: presets come from web/speed_patch_presets.js'),
    ]),
    # Image and prompt browser: sort menu (name A-Z / Z-A, newest / oldest first), remembered in the browser; the server
    # sorts (parameter sort). The image combo list of Load Image uses the same order.
    ("js/sdmlx_image_browser.js",
     """  const sizer = make("label", null, toolbar, "sdmlx-size");
  sizer.title = "Preview size";""",
     """  const sort = make("select", null, toolbar, "sdmlx-action sdmlx-sort");  // ComfyUI-S: sort menu
  sort.title = "Sort order"; sort.setAttribute("aria-label", "Sort order");
  for (const [value, label] of [["name_asc", "Name A–Z"], ["name_desc", "Name Z–A"],
                                ["date_desc", "Newest first"], ["date_asc", "Oldest first"]]) {
    const option = make("option", label, sort); option.value = value;
  }
  sort.value = storedSort();
  sort.addEventListener("change", () => { try { localStorage.setItem(SORT_KEY, sort.value); } catch {} load(); });
  const sizer = make("label", null, toolbar, "sdmlx-size");
  sizer.title = "Preview size";"""),
    ("js/sdmlx_image_browser.js",
     "    if (forceRefresh) query.set('refresh', '1');",
     "    if (forceRefresh) query.set('refresh', '1');\n    query.set('sort', sort.value);  // ComfyUI-S"),
    ("js/sdmlx_image_browser.js",
     'const PAGE = 48;\n',
     'const PAGE = 48;\n'
     '// ComfyUI-S: order of the image and prompt browser, remembered per browser like the preview size\n'
     'const SORT_KEY = "comfyswift.browser.sort";\n'
     'function storedSort() {\n'
     '  try { const v = globalThis.localStorage?.getItem(SORT_KEY); if (["name_asc", "name_desc", "date_desc", "date_asc"].includes(v)) return v; } catch {}\n'
     '  return "name_asc";\n'
     '}\n'),
    ("js/sdmlx_image_browser.js",
     "  .sdmlx-image-browser .sdmlx-size { display: flex;",
     "  .sdmlx-image-browser .sdmlx-sort { padding: 6px 8px; border-radius: 8px; cursor: pointer; }\n"
     "  .sdmlx-image-browser .sdmlx-size { display: flex;"),
]
failed = False
for entry in patches:
    rel = entry[0]
    alternatives = entry[1] if len(entry) == 2 else [(entry[1], entry[2])]
    p = os.path.join(root, rel)
    if not os.path.exists(p):
        print(f"patch-sdmlx-web: missing file {rel}", file=sys.stderr)
        failed = True
        continue
    s = open(p, encoding="utf-8").read()
    if any(new in s for _, new in alternatives):
        continue
    matched = [(old, new) for old, new in alternatives if s.count(old) == 1]
    if not matched:
        print(f"patch-sdmlx-web: {rel} changed, patch did not match", file=sys.stderr)
        failed = True
        continue
    old, new = matched[0]
    open(p, "w", encoding="utf-8").write(s.replace(old, new))
    print(f"patch-sdmlx-web: {rel}")
if failed:
    sys.exit(1)
