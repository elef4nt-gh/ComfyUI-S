<img src="media/icon.png" width="112" alt="ComfyUI-S app icon">

# ComfyUI-S

ComfyUI's node editor in a native Mac app, with an engine written in Swift.

**0.5.68 · Beta** | [Install](#installing-the-beta) | [Performance](#performance) | [Nodes](NODES.md) | [User guide](GUIDE.md) | [Release notes](RELEASE_NOTES.md)

![The ComfyUI-S editor showing an SDXL workflow and its finished illustration of a yellow tram in Lisbon](media/lisbon.png)

## Why I built this

Some image generation apps give you flexibility, others give you speed. I wanted both, so I built a native Mac app around ComfyUI’s node editor to make full use of macOS and Apple Silicon.

The engine runs on MLX and Metal. I tend to believe that's where local image generation on the Mac is heading.

The app comes with [237 built-in node entries](NODES.md), including my own SDMLX suite and parts of popular community packs. It can use the model folders of a ComfyUI you already have.

I am not a programmer and used AI to generate all the code. I also use a hammer to put nails into walls.

## Performance

Average time per image at 1024 × 1024, models already loaded:

| | Steps | M1 Max | M5 Max |
|---|---:|---:|---:|
| Qwen Image 2.1 with Turbo | 8 | 85 s | **10 s** |
| Krea 2 Turbo | 8 | 156 s | **17 s** |
| FLUX 3 Klein Distilled | 16 | 110 s | **17 s** |

Both Macs have 64 GB. M5 Max: whole job with a new prompt each time, up to the saved image (0.5.58). M1 Max: sampling and decoding with the Neural Engine on (0.5.37). Krea ran in INT8 and FLUX in BF16 on both. Qwen ran in INT8 on the M5 Max and in BF16 on the M1 Max. [All benchmarks](BENCHMARKS.md)

### Neural Engine acceleration

On M1 to M4, supported models run on the GPU and the Neural Engine together when there is enough free memory. Krea 2 Turbo on the M1 Max: 156 instead of 222 seconds per image, with a memory peak of 23.8 instead of 16.8 GB. [All models](BENCHMARKS.md#neural-engine-on-m1-max)

## New Mask Editor

Object selection with SAM 2.1 and Apple Vision (macOS 27 or later). Click to add or remove parts, smooth the edge. Brushes and layers included.

[![Apple Vision selects a red panda in the Mask Editor. Inverting the mask selects the forest behind it.](media/mask-editor.webp)](media/mask-editor.mp4)

[Play the 9-second recording](media/mask-editor.mp4)

## Features

- [Model Converter](GUIDE.md#model-converter): BF16 to INT8, with an optional merged LoRA ([timings](BENCHMARKS.md#merged-lora-on-m1-max))
- [Low Memory mode](GUIDE.md#memory-settings) that leaves more room for other apps ([figures](BENCHMARKS.md#automatic-and-low-memory-on-m5-max))
- [Inpaint Detailer](GUIDE.md#inpaint-detailer) for SDXL, Krea 2, MOSS Image and Qwen Image 2.1
- [Hires Fix and Tiled Upscale](GUIDE.md#hires-fix-and-tiled-upscaling) with masks
- Scale image and mask while loading
- Browse images and prompts in subfolders
- [Saved colors](GUIDE.md#picking-a-brush-color) in the mask editor
- [Control-Tab](GUIDE.md#switching-workflows) between workflows
- Drop an MP4 with an embedded workflow on the canvas to reopen it
- [Separate metadata settings](GUIDE.md#app-data-and-privacy) for PNG and MP4
- Fast launch

## Live preview

**SDMLX Save Image** shows the full image while it is sampling. With the Inpaint Detailer, the preview shows the edit inside the full image.

[![SDXL sampling in ComfyUI-S, from the first rough shapes to a yellow tram above the river in Lisbon](media/live-preview.webp)](media/live-preview.mp4)

[Play the 9-second recording](media/live-preview.mp4) · SDXL, Juggernaut XL Ragnarok, loading and final decoding cut.

## Templates

52 workflows in **Templates → SDMLX Suite**, with [downloads for missing models](GUIDE.md#how-templates-find-models).

| [![A tree frog on a banana leaf](Tools/sdmlx-templates/previews/sdmlx_krea2_turbo-1.jpg)](Resources/sdmlx-templates/sdmlx_krea2_turbo.json) | [![A fox in a misty pine forest](Tools/sdmlx-templates/previews/sdmlx_flux3_klein_distilled-1.jpg)](Resources/sdmlx-templates/sdmlx_flux3_klein_distilled.json) | [![A paper campsite under a crescent moon](Tools/sdmlx-templates/previews/SDMLX_MOSS_DMD8_BF16-1.jpg)](Resources/sdmlx-templates/SDMLX_MOSS_DMD8_BF16.json) |
|:---:|:---:|:---:|
| **Krea 2 Turbo** | **FLUX 3 Klein** | **MOSS Image** |

LTX-2.3: [video with audio](Tools/sdmlx-templates/previews/sdmlx_ltx23_distilled_t2v.mp4), clips can [continue from the last frame](GUIDE.md#continue-an-ltx-shot).

## Installing the beta

Apple silicon Mac (M1 or later), macOS 14 or later. [Memory and disk space](GUIDE.md#memory-and-disk-space)

Download the [DMG](../../releases), then drag **ComfyUI-S** to **Applications**.

This beta is ad hoc signed and Apple has not notarized it. If macOS cannot verify the developer, follow the [first-launch instructions](GUIDE.md#installing-the-beta).

---

[Build from source](GUIDE.md#build-from-source) · [GPL-3.0](LICENSE) · [Third-party notices](Tools/licenses/NOTICES.md) · [Report a problem](../../issues) ([what to include](RELEASE_NOTES.md#test-coverage-and-limits))
