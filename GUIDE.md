# ComfyUI-S

Run the ComfyUI editor on an Apple Silicon Mac with a local Swift and MLX engine. The app uses the GPU and requires no Python installation.

**0.5.69 · Beta** · [Release notes](RELEASE_NOTES.md) · [Install](#installing-the-beta) · [Templates](#images-in-templates) · [Image browser](#linked-image-folders) · [Load Prompt](#load-prompt) · [Mask Editor](#painting-and-erasing) · [Model folders](#how-templates-find-models) · [Privacy](#app-data-and-privacy) · [Licenses](#license)

## Installing the beta

You need an Apple Silicon Mac (M1 or later). The app targets macOS 14 and later. Most testing has been on macOS 26 and 27. Please include your chip, memory and macOS version when reporting a problem.

This beta is ad hoc signed. Apple has not notarized it or verified the developer. Download the disk image and its SHA-256 checksum from the project's release page. Only proceed if you trust the source.

1. Compare the disk image with the published checksum. In Terminal, run `shasum -a 256` followed by a space and the path to the downloaded DMG. Stop if the values differ.
2. Open the DMG, drag **ComfyUI-S** to **Applications**, eject the disk image and open the installed copy.
3. If macOS says it cannot verify the developer, dismiss the dialog. Open **System Settings → Privacy & Security**, scroll to **Security**, choose **Open Anyway** for ComfyUI-S and confirm. See [Apple’s instructions](https://support.apple.com/en-us/102445). Stop if macOS reports damage or malware. Leave your Mac’s security settings enabled.
4. Choose an existing ComfyUI models folder or download one SDXL checkpoint (about 7 GB). In **Templates → SDMLX Suite → SDXL**, open **SDXL: Text to Image**. Click **Run**. When the Lisbon tram poster appears in **SDMLX Save Image**, look in your Output folder for the PNG.
5. For updates, download a newer release and replace the app in Applications after quitting it. Back up your workflows and app data before upgrading.

For model downloads, allow `comfyui-s-server` to connect to `huggingface.co` and `hf.co` if you use a firewall such as Little Snitch.

The Mac app and the included SDMLX templates use English. The local editor defaults to English and remembers any language you select in its own settings. Changing the editor language affects the built-in ComfyUI interface. App settings, SDMLX messages and template notes stay in English.

### Memory and disk space

For a first run with 16 GB of unified memory, try SDXL with a single image. Smaller Macs and older macOS versions have less test coverage. Resolution, frame count and model precision affect memory use. For FLUX.2 Klein 9B, Krea 2, Qwen Image 2.1, MOSS or LTX video, plan for 48–64 GB.

Most model sets need 7–40 GB of disk space. MiniMax H3 needs about 49.3 GB for its three files. The downloader reserves another 5 GB. Leave extra space for outputs, swap and any converted checkpoints.

### Neural Engine performance on M1 Max

Sharing temporary buffers between layers reduced both render time and peak memory in our M1 Max tests. Compared with the previous Neural Engine implementation, the rendered pixels were identical.

| Model | Average time per image | Peak process memory |
| --- | ---: | ---: |
| MOSS Image INT8 ConvRot with DMD Latest merged | 68.6 → 62.5 s | 31.5 → 20.1 GB |
| Qwen Image 2.1 BF16 with Turbo LoRA | 95.6 → 84.6 s | 38.1 → 26.5 GB |

Each test used four prompts in two passes at 1024 × 1024 and eight steps. Times cover sampling and decoding after warm-up. Memory is the highest process footprint across both passes with text encoded separately. Results vary by Mac and workflow.

### Automatic acceleration for Krea and FLUX

On M1–M4 Macs, Krea 2 and FLUX Klein can share work between the GPU and Neural Engine. Leave **Memory Usage** and **Use Neural Engine** on **Automatic**. The app checks installed memory and the memory available after loading the transformer before each run. **Low Memory** or **Use Neural Engine → Off** keeps these models on the GPU.

| Model | Minimum installed | Available on first run | Maximum credit for reused weights |
| --- | ---: | ---: | ---: |
| FLUX.2 Klein 4B | 24 GB | 10 GiB | 2 GiB |
| FLUX.2 Klein 9B | 36 GB | 12 GiB | 4 GiB |
| FLUX.3 Klein BF16 | 24 GB | 10 GiB | 3 GiB |
| FLUX.3 Klein INT8 ConvRot | 24 GB | 11 GiB | 3 GiB |
| Krea 2 | 32 GB | 12 GiB | 6 GiB |

These thresholds control acceleration only. Later runs count reusable Neural Engine weights toward available memory, up to the limit shown. The thresholds are based on the benchmarks above. Results on other chips or with less memory may differ.

On M1 Max, using the Neural Engine reduced render times and increased peak process memory. Image details can differ between modes even with the same seed.

| Model | Average time, GPU → GPU + Neural Engine | Peak memory, GPU → GPU + Neural Engine |
| --- | ---: | ---: |
| FLUX.2 Klein 4B BF16 | 29.3 → 25.7 s | 14.0 → 16.1 GB |
| FLUX.2 Klein 9B BF16 | 60.3 → 49.9 s | 24.4 → 28.5 GB |
| FLUX.3 Klein Distilled BF16 | 125.8 → 110.4 s | 16.0 → 18.7 GB |
| FLUX.3 Klein Distilled INT8 ConvRot | 163.5 → 123.2 s | 11.4 → 14.3 GB |
| Krea 2 Turbo INT8 ConvRot | 221.8 → 155.7 s | 16.8 → 23.8 GB |

Each test used four prompts in two passes at 1024 × 1024, with four steps for FLUX.2, sixteen for FLUX.3 and eight for Krea 2. Times cover sampling and decoding after warm-up, with text encoded separately.

### App data and privacy

Open **Settings → App Data Folder → Show in Finder**. The default location is
`~/Library/Application Support/ComfyUI-S/`. Version 0.5.5 and later migrate older folders on first launch.

| Folder | Contents |
|---|---|
| `workflows/` | Saved workflows and their subfolders |
| `session/` | Open tabs and drafts in `storage.json`, editor settings and other user data |
| `logs/` | `server.log` and `server-vorher.log` |
| `cache/` | Thumbnails, Neural Engine programs and SAM2 cache |
| `temp/` | Temporary images and videos |

Choose **Change…** to move these five folders to an empty folder, including on an external SSD.
The app verifies the copy before switching. Quit the app before disconnecting the drive.
If the drive is missing at startup, reconnect it and choose **Restart**. Include the hidden
`.comfyui-s-id` file in backups. It identifies your data folder. The app marks `cache` and `temp`
for exclusion from backups where supported.

Use **Storage Usage and Cleanup** to clear individual categories. Save any open drafts as workflows first.
Saved workflows and settings are kept.

Under **Settings → Images and Videos**, choose separately whether to include generation
data in PNGs and MP4s. Both are on by default. When upgrading, MP4 starts with your
existing PNG choice. Changes apply from the next local job, including previews.
Existing files and automatic recovery of open tabs are unaffected.

**Save Video** and **Video Combine** embed the prompt and available workflow in MP4
files (H.264 or H.265). In Video Combine, turning off `save_metadata` omits both even
when MP4 metadata is enabled in Settings. A workflow cannot override a disabled setting.
Anyone who receives an exported file can read its embedded data. Turn off the relevant
option before rendering files you plan to share without it.

Drag a single original MP4 or PNG onto an empty part of the canvas to reopen its workflow.
Keep the source images and models available separately. Older videos and videos processed
by other apps may lack workflow data. GIF export is unchanged.

On first launch, the app uses `~/ComfyUI-Shared/input` and `~/ComfyUI-Shared/output` in your home folder.
It creates any missing folders and reuses existing ones. If another app uses the same folders, both apps see the same files.
Upgrades keep your selected paths and existing input and output folders under `~/Library/Application Support/ComfyUI-S/data/`.
You can change each folder independently in **Settings**.

**Load Image** and [**Load Prompt**](#load-prompt) both browse **Input** and **Output**.

The app’s own models folder is `~/Library/Application Support/ComfyUI-S/models/`.
macOS manages app preferences, WebKit data and system caches separately.

The local server accepts connections only from this Mac. This beta has no automatic update check. Model downloads contact the selected model host. Comfy Cloud is a separate online mode.

### Linked image folders

**Load Image**, **SDMLX Load Image Scale** and **SDMLX Load Image Advanced**
load the selected image directly when you open a workflow. Opening a menu
or the browser lists the current folder. Search includes its subfolders.
In folders with more than 500 images the menu opens the browser directly.

In **SDMLX Load Image Scale**, turn **Scale to MP** off to use the original size.
The number stays available for the next time you turn scaling on. Narrow nodes
show the separate **Original size** option.

After saving a mask, the node uses the edited image. The browser highlights the
original file in its folder. The arrow buttons step from that file. Selecting
the original again loads the unedited image.

Switch between **Input** and **Output** at the top. In the Mac app, click **+**
to pin another folder in both the image and prompt browsers. Each loader
remembers its subfolder for each tab. The slider changes the thumbnail size.

Pinned folders are read-only in the browser. Files stay where they are. Clicking
**×** beside a tab unpins it from both browsers and leaves its files untouched.
The app remembers pins on this Mac. A workflow uses a local folder ID and a
relative filename for a pinned image. Reconnect an offline drive or pin the same
folder again to reopen the image. When moving a workflow to another Mac, select
the image there. Imported prompt text stays in the workflow.

<img src="media/guide-browser.png" width="640" alt="Browse images with Input selected, a subfolder search field and the thumbnail size slider next to Name A–Z.">

The loaders share folder lists in memory for up to 30 seconds. Uploading,
deleting or pressing **R** clears the lists. Thumbnails can stay in the
disk cache across app restarts.

The image browser follows symbolic links to files and subfolders in Input and Output,
including folders on external drives. Workflows keep the relative path through the link.
Broken links and links that lead back to a folder already on the current path are skipped.

**Delete** moves the selected item to the macOS Trash. For a symbolic link to an
individual image, this removes only the link. Inside a linked folder, deleting a
regular image moves the original file to the Trash.

### Load Prompt

**SDMLX → Utilities → SDMLX Load Prompt** stores up to ten prompts in a workflow.
Choose a slot and click the folder icon to browse **Input**, **Output** or your pinned folders.
Pick a `.txt` file or an image with embedded ComfyUI prompts. If the image contains several
prompts, click the one you want. Here, clicking **Positive** loads the portrait description
into slot 2 and leaves the rest of the workflow in place.

<img src="media/guide-prompt-loader.png" width="640" alt="Browse prompts for slot 2. The selected portrait PNG offers a positive description and a negative prompt beside the file gallery.">

You can edit the text in the slot. Connect the node’s `prompt` output to the `text` input of **SDMLX CLIP Text Encode**.
Use **+** to open a file from another folder, or drop it directly onto the node.

### Switching workflows

With the editor in focus, press **Control-Tab** for the next open workflow or
**Control-Shift-Tab** for the previous one. Both shortcuts wrap around at the ends.

### Reading the log

Open **Logs** at the bottom of the editor or **Log** in the Mac app. The progress
line shows completed iterations, elapsed time, estimated time left and average speed.
Turn off **Follow output** in the Mac log window to read earlier entries.
The log file keeps completed progress lines. A job summary includes elapsed time,
executed and cached nodes, and peak server memory. Queue time is shown separately.
Logs can contain model names, seeds, file paths and error messages. Review them
before sharing.

## Supported features

- Generate images with SDXL, FLUX.2 Klein 4B and 9B, FLUX 3 Klein Distilled (BF16 and INT8 ConvRot), Krea 2, Z-Image Turbo, Qwen Image 2.1, MOSS Image, Ideogram 4.6 and MiniMax H3 Image.
- Use ControlNet, IP-Adapter, FaceID, DMD2, Lightning and Tiled Upscale with SDXL, or edit images with Krea 2 LoRAs.
- Generate LTX-2.3 video with audio from text, a starting image, keyframes or FaceID. Use RIFE to interpolate frames.
- Load full-precision, FP8 and INT8 (ConvRot) `.safetensors` files and SDMLX Suite `.sdmlx` packages.
- Use LoRAs, inpainting, detailers, object selection in the mask editor, live previews, the queue, history and optional workflows in PNGs.
- Reuse cached results for unchanged nodes.

Python custom nodes, FLUX.1 and Qwen Image 2511/2512 are unsupported. The editor highlights unknown nodes in red.

### Images in templates

Click **Browse images** on **SDMLX Load Image Scale** to choose a file from
Input or Output. **Original size** keeps the image and mask at their source
resolution. Some editing templates set a megapixel target instead.

**SDMLX Save Image** shows a live preview of the full image and saves the
finished PNG in Output. Set **preview** to **off** to skip the live preview.
Intermediate views such as crops and edge maps remain temporary.

### SDXL FaceID and ControlNet

Open **SDXL** in Templates and choose an SDXL checkpoint. Both examples
use a fixed seed so you can compare the same scene with and without guidance.
Choose **Download** for one missing file or **Download All** for the suggested
add-ons. If prompted to choose a base model, pick one SDXL checkpoint separately.
Keep the template open. When the files are ready the loader menus and warnings
update automatically. Press **Run** without reopening the workflow. The app
downloads these weights separately. Check each model's terms before downloading.

**FaceID Plus V2** uses a portrait and a prompt for the new scene. Use one
clearly visible face in a photo you have permission to use. Switch off
`enabled` in **SDMLX FaceID AIO** to compare. Try a small increase in
`identity_bias` for a closer match, or reduce `img_details_v2_only` to
transfer less visual detail from the reference.

The [FaceID model](https://huggingface.co/h94/IP-Adapter-FaceID#non-commercial-use)
and [InsightFace pretrained models](https://github.com/deepinsight/insightface#license)
are for **non-commercial research only**. This template needs about 4.2 GB of
additional files if none are installed.

| Model folder | Files used by the FaceID example |
|---|---|
| `ipadapter` | `ip-adapter-faceid-plusv2_sdxl.bin` |
| `clip_vision` | `CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors` |
| `insightface/models/buffalo_l` | `det_10g.onnx` and `w600k_r50.onnx` together |

**ControlNet Canny** turns a lighthouse photo into a woodblock print.
Connect a different image to **SDMLX Canny** to extract new edges. Lower
both thresholds to pick up finer lines. Compare the edge preview with the
generated image. In **SDMLX Apply ControlNet**, adjust `strength` or
`end_percent` to change how closely the image follows those edges.
Set `strength` to zero for a comparison. The template uses
[Union ProMax](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0)
in `controlnet` (about 2.5 GB).

### FLUX.2 Klein 9B

The standard and KV templates use different checkpoints. For the standard
9B model, **Open Page** takes you to the [FP8 model page](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8).
If Hugging Face requests access, sign in, review the terms and complete the
access request. Download `flux-2-klein-9b-fp8.safetensors` into
`models/diffusion_models/` under your chosen ComfyUI folder. If you already
have the official standard BF16 file, `flux-2-klein-9b.safetensors`, you can
use it directly. The KV editing templates need the [KV variant](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-kv-fp8).

If you see HTTP 403, check that the signed-in account has access to the
specific file. After adding files manually, focus the canvas and press **R**
once to refresh model menus. Check the selection in the loader before running.

### FLUX 3 Klein Distilled

Open **FLUX 3 Klein** and choose **Text to Image** or **Image Edit** in BF16 or INT8.
The templates use the Universal Loader, Euler with the Simple schedule, 16 steps, CFG 1
and denoise 1. The negative prompt is unused at CFG 1.

Request access to the [distilled model](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy)
on Hugging Face. Choose one checkpoint and put it in `diffusion_models`.

- **BF16** · `flux3-image-klein-bf16.safetensors` (11.1 GB)
- **INT8 ConvRot** · `flux3-image-klein-int8-convrot.safetensors` (5.8 GB)

Both variants share these files under your models folder.

- `text_encoders/qwen3vl_4b_fp8_scaled.safetensors`
- `vae/flux2-vae.safetensors`

The Universal Loader can reuse an existing Qwen3-VL 4B encoder and full FLUX.2
VAE. For **Image Edit**, load a photo, describe the change and run the workflow.
The example repaints a Lisbon tram. Set **Edit resolution** to 0.25 megapixels
for a quick test or 1 for more detail. Both sides round to multiples of 16.

The encoded reference goes into positive conditioning through **Reference Latent**.
Keep the sampler's target latent empty and denoise at 1. To combine images, chain
one Reference Latent per image in prompt order, up to ten. Core workflows can
also use **Set Reference Multi Latent** and its empty output for the target size.
For **FLUX 3 Klein Distilled** BF16 and INT8 ConvRot, connect a LoRA loader
between the model loader and sampler. Standard model LoRAs with fixed or scheduled
strength work for both text-to-image and Image Edit. Multiple LoRAs can
be combined. Edit-only layers take effect when a reference image is connected.
FLUX 3 Base and masked inpainting are unsupported.

### Scheduling a LoRA

Connect **SDMLX Scheduler** to `lora_scheduler` on **SDMLX LoRA Loader**.
The curve replaces the loader's strength for the image model. It leaves the
text encoder unchanged. Use **blend in** to add more influence toward the end,
**blend out** to start strong, or **bell** for a peak or dip in the middle.
Under **Advanced**, set a narrower time window to turn the LoRA off outside it.
Each image starts at 0% and reaches 100% on the last sampling step.
A single step uses the starting value.

This works with SDXL, Krea 2, Qwen Image 2.1, MOSS, FLUX.2, FLUX 3 Klein
Distilled, Z-Image, Ideogram 4 and MiniMax H3 Image. Chain individual loaders
for independent curves. The Multi LoRA Loader keeps its fixed strengths.
Use a separate LoRA file with the original model to vary its strength.
Weights already merged into a checkpoint are fixed. LTX retains its own stage controls.

### Hires Fix and tiled upscaling

The Hires Fix `scale_factor` multiplies both dimensions. At 1.5×, a 1024 × 1024
image becomes 1536 × 1536, or 2.25 times as many pixels. Check the target size
in the log when comparing sampling times with text-to-image.

**SDMLX Hires Fix** samples the whole image once. SDXL, MOSS Image and Krea 2
share a 16-pixel grid and a 4.5 MP limit. Both dimensions round up to the grid.
Older SDXL workflows rounded up to 64 pixels, so check the size before comparing
results. The source image can come from any model. Use the upscaling model’s
VAE and text encoder for both prompts.

Open **Advanced** to set a custom width and height, choose Lanczos, bicubic or
bilinear resizing, disable CFG, select a speed patch or change VAE decoding.
Auto splits the decode into tiles starting at 2.5 MP. Select **tiled** to set
tile size and overlap. Connect a mask to reveal the four mask controls.

**SDMLX Tiled Upscale** samples overlapping tiles for larger outputs with SDXL
and Krea 2. Its optional Tile ControlNet input only accepts SDXL controls.

#### Krea 2 Turbo settings

Use `euler`, `simple` and CFG 1 for both workflows.

- **Hires Fix** — For a light 1.5× upscale, start with `denoise` 0.15 and **2 steps**.
  At this low denoise, 8 steps can leave dark speckles or blotches on smooth surfaces.
  If they persist, try 1 step.
- **[Inpaint Detailer](#inpaint-detailer)** — To replace the masked area, use the Krea 2 template
  defaults of **8 steps**, `denoise` 1.0 and `krea2_mode` **Standard**. For subtle edits at
  `denoise` 0.15, try **Turbo Fixed** if speckles appear. It runs a single step at that setting.

#### Krea 2 Turbo modes for Tiled Upscale and Inpaint Detailer

The `krea2_mode` menu is available in **SDMLX Tiled Upscale** and **SDMLX Inpaint Detailer**.
**SDMLX Hires Fix** always uses the selected sampler and scheduler.

- **Standard** (default) uses your usual sampler and scheduler. Keep this for Raw.
- **Turbo Fixed** uses the last part of the original eight-step Euler / Simple
  schedule. Denoise rounds to the nearest eighth, with at least one step above
  zero. At 0.15 it runs one step, at 0.25 two, at 0.5 four and at 1 all eight.
- **Turbo Adaptive** uses your chosen step count and the starting noise level
  of Simple at the selected denoise. At 8 steps and 0.15 it takes seven equal
  steps from σ 0.360 to 0.180, then one final step to zero.

Both Turbo modes use Euler, override the scheduler and Sampler Zoo, and skip
extra `detail_steps`. CFG stays adjustable. Denoise 0 skips sampling. With only
one step, the detailer uses the soft mask directly to preserve grey values.
Other model families ignore the menu. Workflows saved with
`krea2_turbo_fixed_steps` enabled open in Turbo Fixed. The old API flag also
works when the new mode is omitted.

### Local captioning and text generation

Connect **SDMLX LLM Loader → clip** to **SDMLX Generate Prompt** or **Generate Text**.
For captions, select a model marked **Vision**, connect **Load Image** to the
generator and leave **use_default_template** on. Connect **generated_text** to
**Show Any** to read the result. For a text-only task, leave the image disconnected.
The existing CLIP loaders still handle diffusion conditioning.

For repeated captions or prompts, open **Advanced** in either generator and turn on
**keep_model_loaded**. The workflow saves this setting. ComfyUI-S can then reuse
one language model across image renders, even in **Low Memory** mode. The image
model can also stay loaded when there is room. Switching generators to a different
model, freeing models manually or running low on memory releases the retained weights.
On macOS 15 or later, ComfyUI-S also asks Metal to keep the weights resident
when the memory budget allows. This leaves less RAM for other work.
The switch defaults to off, including in older workflows. It does not change the
generated text or force a reload when a cached result is available.

For Qwen 4 checkpoints with MTP weights, **mtp** controls how many tokens the
draft head proposes. **auto** uses one proposal per round. **off** runs the main
model alone. **2** through **5** try longer drafts, which can cost more time
when the model rejects them. Older tree presets fall back to **auto**.
MTP also works when image and text tokens cross 2,048. The log reports vision
time and input token counts. Time to first token includes model loading and
image processing. Decoding speed counts tokens after the first. The acceptance
rate counts only proposals the main model checked. Wording can vary with MTP.

The loader searches `models/LLM`, `models/text_encoders`, `models/clip` and
`models/SDMLX/text_encoders` in configured model folders, including subfolders.
Keep each language model package in its own folder with the configuration,
tokenizer, processor files and weights together. Refresh the model list after adding one.
The menu reads configuration and tensor headers. The weights load when generation starts.

| Label | Meaning |
| --- | --- |
| Text | Can generate text from a prompt |
| Vision | Can use images for captions |
| Thinking | Supports the generator’s thinking option |
| MTP | Includes a supported Qwen 4 draft head for faster text generation |

The loader supports local Qwen 3.5, 3.8 and 4 packages, MOSS, Gemma 3 12B packages
and compatible Qwen 3 text encoders. Single-file Qwen 3 and Qwen 3-VL encoders
generate text only here. Gemma packages need vision weights for captioning.
Qwen2-VL support uses [MLX Swift LM](https://github.com/ml-explore/mlx-swift-lm/tree/3.33.0)
and was tested with an unquantized Qwen2-VL 2B Caption-it folder. It requires
`config.json`, `tokenizer.json`, `preprocessor_config.json` and the model safetensors.
Other model architectures and quantized Qwen2-VL packages are not supported by this adapter.

For a repeatable comparison, switch **Sampling Mode** and **Thinking** off and use
the same image, instructions and token limit. Check captions against the image,
especially small details, text and inferred locations.

### Moving models between subfolders

When a workflow opens, each loader first looks for the saved relative path. If
that path is missing, a unique filename in the loader’s model list is enough.
This also works for paths saved on Windows. The editor shows the new path and
includes it the next time you save. If several folders contain the same filename,
choose the intended model in the loader. API workflows use the same matching rules.

### How templates find models

Templates use the Universal Loader’s model checks. Keep SDXL checkpoints in
`checkpoints`, other single-file checkpoints in `diffusion_models`, text encoders in
`text_encoders`, VAEs in `vae`, and packages in `SDMLX`. Subfolders are supported.
The app reads tensor names, dimensions and package metadata without loading weights
into GPU memory. It prefers compatible catalog versions when several files match.
You can still choose another model in the loader.

For example, Krea 2 edits need a Qwen3-VL 4B encoder with a vision tower. Renaming a
plain Qwen3 encoder will not make it compatible. Some variants share the same tensor
layout. For FLUX.2 Klein 9B and 9B KV the app also checks variant metadata or the
catalog release size. The official Klein 9B BF16 file lacks a variant label. The app
checks three small weight samples to recognize that release even if you rename it.
Other unlabelled variants may still require manual selection.

For LTX 2.3 split packages with the same relative path in several model folders,
the template and sampler both skip empty or incomplete copies and use the first
complete package. LTX 2.3 Dev templates prefer a checkpoint identified as Dev.
They also accept complete LTX 2.3 checkpoints with version metadata but no variant
label, as is common with fine-tunes. Check the selection if you have several.
Distilled templates still require an identifiable Distilled model.
Specific LoRAs, acceleration patches and auxiliary tools still use catalog names.

Use **Dismiss** to skip a download suggestion or **Dismiss All** to hide the card.
Skipped models are excluded from **Download All**. Your selections stay in place
and active downloads continue. Reopening the template checks for missing files again.

### Stopping a run

Stop cancels the current job. The next queued job can still run. The server
checks for cancellation between nodes and, where supported, while loading
weights and between model blocks within a sampling step. An operation already
running on the GPU may still need to finish.

### Painting and erasing

In the Mask Editor, choose a tool on the left and a layer on the right.
Choose **Mask Layer** to change the selection or **Paint Layer** to paint in
color. Click the layer name to edit it. The eye only changes visibility.
**Image Layer** is the read-only original. To remove a colored stroke, choose
**Paint Layer** and **Eraser**. The eraser stays active when you switch layers.

<img src="media/guide-layers.png" width="226" alt="Paint Layer is highlighted. All three layers are visible and Image Layer is locked.">

### Picking a brush color

On **Paint Layer**, click one of eight preset colors, or click **…** for the
macOS color palette. To sample an existing color, click the eyedropper and
move the crosshair over the image.
The magnifier shows the pixel under the crosshair and its hex color. Click
to use it or press **Esc** to cancel. Picking includes RGB paint and ignores
the mask tint. It leaves the undo history unchanged.

In the second row, click **+** to keep the current color across images and
app restarts. Click a saved color to use it or Option-click to remove it.
The row holds up to nine saved colors. Remove one to bring **+** back.

<img src="media/guide-palette.png" width="230" alt="Eight preset colors and the palette button above the plus button and three saved colors. Blue is selected.">

### Selecting objects

In **Select Object**, click a subject or drag a rectangle around it.
Refine the selection with clicks to include areas and Option-clicks or
right-clicks to exclude them. On macOS 27 or later, **Apple → Brush** also
lets you drag over the inside of a subject. Shift-drag works as a shortcut
in Apple mode. Make your brush strokes first, then refine with clicks.
Press **Enter** to apply or **Esc** to discard.

To mask the background, select the subject, click **Apply**, then **Invert** in the top toolbar.
The dark overlay shows the masked area.

| Subject selected | After **Apply** and **Invert** |
|:---:|:---:|
| <img src="media/guide-selection.png" width="190" alt="The red panda is masked. A green plus marks the click on its forehead."> | <img src="media/guide-inverted.png" width="190" alt="The forest is masked and the red panda is clear."> |

### Smoothing mask contours

In the Mask Editor, open **Select Object → Refine Edges → Smooth**. With an object selected,
the slider adjusts its contour. With no pending selection, it previews changes to the
entire painted or saved mask. This works without an object selection model.

<img src="media/guide-edges.png" width="228" alt="Refine Edges with Smooth set to 2 for the selection, above Shrink, Grow, Apply and Discard.">

Each preview starts from the same mask. Set the slider to **0** or press **Esc** to
restore the original contour. **Apply** or **Enter** records the adjustment as one
undo step. Pixels that stay in the mask keep their exact opacity. New pixels take
the opacity of a nearby painted pixel. High settings can remove fine details.
For a softer transition in the Inpaint Detailer, use `soft_mask`.

### Masked upscaling

Connect a **MASK** to `denoise_mask` on **SDMLX Hires Fix** or **SDMLX Tiled Upscale**.
White uses the full `denoise` setting. Black uses `denoise_min` (default 0.15, capped at `denoise`).
Grey areas join the same sampling run progressively later as they get darker.
For example, try 0.50 for fur and 0.15 for facial features. Set the minimum to 0 to keep
black areas of the resized image unchanged in the image output.

Use `mask_blur` to soften transitions in output pixels (default 16, 0 for sharp edges).
Enable `invert_mask` to swap black and white. An empty or disconnected mask applies `denoise` to the entire image.
You can clear the mask and leave the cable connected. A mask whose highest value is 1/255 or less
counts as empty to allow for slight transparency in PNG files. The check runs before inversion, once per image.

Use `detail_steps` (0–32, default 0) to add smaller steps at the end of masked sampling.
For example, with 10 steps, `denoise` 0.70 and `denoise_min` 0.15, try 6 detail steps.
The sampler subdivides the last two intervals. Black areas get about 8 effective steps
instead of 2, and white areas get all 16. The starting noise and mask entry points stay
the same. This takes extra sampling time on every tile, with no second VAE pass.
Black stays protected at a minimum of 0. Empty or disconnected masks and a minimum
at or above `denoise` skip the extra steps.

### Inpaint Detailer

For SDXL, MOSS, Krea 2 and Qwen Image 2.1, the soft mask controls sampling.
The detailer keeps the full rendered result up to the last nonzero pixel of the
processed mask inside the crop. This also applies to the full-image preview.

Leave `crop_blend` at 0 when Differential Diffusion already gives a smooth transition.
If you see a seam from a slight color or texture mismatch, try 2–4 pixels.
The fade extends only outwards into the available crop margin. It cannot correct
misaligned shapes. Increase `crop` if there is too little space for the fade.

For Krea 2 Turbo, see [denoise and step settings for inpainting and upscaling](#krea-2-turbo-settings).

#### Qwen Image 2.1

Keep `denoise` at 1. Set `soft_mask` to 0 for the original reference-only edit.
For a gradual transition, start with `soft_mask` 16 and `soft_mask_strength` 1.
Qwen receives the crop and its softened mask as references. During sampling,
Differential Diffusion lets white areas change first and darker greys join later.
Black stays protected during sampling.

At strength 0 the same soft mask applies at every step. Intermediate strengths
mix this with Differential Diffusion. Use `edge_shift` to move the transition
outwards before sampling.

### MiniMax H3 Image

**MiniMax H3 Image: Text to Image** starts at 2048 × 2048 with six Euler
steps and the Simple scheduler. Allow several minutes on earlier Macs.
The download includes the image model, a Qwen3-VL text encoder and a VAE.

For the checkpoint’s own noise schedule, set **KSampler** to `lcm` with scheduler `minimax_h3`,
**6 steps**, **CFG 1** and **Denoise 1**. Choose `simple` for other step counts. Existing workflows keep their settings.

For LoRAs, connect **Load Diffusion Model → Load LoRA (Model Only) → KSampler**.
Model strength also applies to both Token Refiner blocks if the LoRA includes their weights.
Changing the LoRA refines the prompt again with the new weights.

### Model Converter

Open **ComfyUI-S → Model Converter…** and select a complete BF16
`.safetensors` checkpoint. MOSS Image also accepts FP16. The app detects the family from the tensors and
offers the corresponding formats. Conversion runs locally on the CPU, checks
available disk space before writing and keeps the original file.

**Krea 2 Raw and Turbo**

- **INT8 ConvRot · MSE** converts the 224 large image projections. It chooses
  a clipping threshold for each row by minimizing the mean squared error over
  80 candidate scales. The text fusion weights stay in BF16 on disk. Allow
  about 13.5 GB. The M5 GPU option can still convert text fusion at load time.
- Select an optional standard LoRA or a LoKr with two full factors. Native,
  Diffusers and Kohya layer names are recognized. DoRA, decomposed LoKr and
  adapters that modify unsupported layers cannot be merged.
- **BF16** merges without INT8 conversion and keeps the source tensor types.
  Allow about 26.3 GB.

**Qwen Image 2.1**

- Choose the BF16 transformer or its `.sdmlx` package. For Turbo, select
  the Qwen Turbo r128 LoRA or its `.sdmlxpatch` package at strength 1.
- **BF16** merges and saves the weights (14.23 GB). **INT8 ConvRot · MSE**
  quantizes directly from the FP32 merge (7.26 GB). Use an unquantized source.
- For the official Turbo r128 merge, use **8 steps, Euler, CFG 1, denoise 1**
  and **Speed Patch → None**. The sampler reads the merge marker and uses the
  Turbo curve even without the original patch file. Connected sigmas override
  that curve. Other step counts and partial denoise use the selected scheduler.
  To change the merged strength, start from the original checkpoint.
- On M5 and later, turn off automatic conversion of floating-point weights
  when comparing BF16 with INT8.

**MOSS Image**

For a first image, open **MOSS Image → Fast (DMD 8 Steps)**. Download the
missing models when prompted. The template uses DMD Latest at strength 1,
8 steps, CFG 1, Euler and the MOSS scheduler. Existing INT8 ConvRot models
can load directly. Follow the author's settings for community models.

On M5 or later with macOS 26.2 or newer, open **Settings → 8-bit Inference**,
enable **Run image and video models in 8-bit mode** and select **Apply and
Restart Server**. Supported floating-point models can run in INT8 without
saving a new file. Fine details may change.

For a series of images, open **Settings → MOSS Image**, enable **Cache MOSS
speed patches in memory** and select **Apply and Restart Server**. This option
is off by default and works on all supported Macs. The first run merges one
supported patch into a BF16 or FP16 checkpoint in memory. The cache uses BF16
or, when GPU 8-bit inference is active, INT8 ConvRot. Neural Engine use is
independent of this setting.

The first run takes extra time and memory. Image details and composition can
change. The app reuses the merge until you change the model, patch or strength,
unload the model or quit. Already quantized checkpoints, unsupported patches
and runs with insufficient free memory use separate LoRAs. Keep just one
speed patch active.

Some older MOSS packages store BF16 weights reconstructed from INT8 ConvRot.
Repeating the same INT8 rounding after a merge can erase small LoRA changes.
When the weights show this pattern, the INT8 speed patch cache leaves the
LoRA separate and logs the reason. The Model Converter also shows a warning
if you choose an INT8 merge for these weights.

For a reusable file, open **Model Converter…** and choose a complete MOSS
Image BF16 or FP16 transformer. For an SDMLX package, select the file inside
its `transformer` folder and save outside the package.

1. Optionally select one compatible LoRA and its strength.
2. Choose **INT8 ConvRot · MSE** for about 5.4 GB. The converter merges in
   FP32 before quantizing 168 image projections across 42 blocks. Both fused
   and separate Q/K/V adapters are supported. **BF16** saves a merged model
   without INT8 quantization and takes about 10.2 GB.
3. Load the new file and keep the sampler settings for the patch. Disable
   the separate LoRA. ComfyUI-S skips a recognized DMD already recorded in
   the checkpoint's merge metadata. For third-party files without this
   information, check the model description before adding a speed patch.

**LTX 2.3 22B**

- **INT8 ConvRot Full** converts all 1,344 large projections. Allow about 28 GB.
- **INT8 ConvRot HQ** keeps 112 projections in the first and last two blocks
  in BF16. Allow about 30 GB.
- **BF16** merges at source precision. Allow about 47 GB.
- Keep stage-specific LoRAs separate, including the second-stage distillation
  LoRA for keyframes.

**Merging** is optional for INT8 and required for BF16 output. Select one
compatible LoRA and set its strength. The converter applies the adapter before
quantization and records its filename and strength in the output header. Use
the new checkpoint without adding the same LoRA again. The converter rejects
incomplete matches and already quantized inputs.

For standalone files the default destination is next to the original. To use the result immediately in
the Universal Loader, choose a folder under a configured `diffusion_models` root.
Cancel removes the unfinished file. Existing checkpoints are never overwritten.

### LTX-2.3 prompts

Gemma 3 automatically uses 256, 512 or 1,024 positions depending on prompt
length. The 1,024-token limit is unchanged. While the LTX model stays loaded,
the app reuses the parsed tokenizer in memory even when you change the prompt.
Switching text encoders clears the previous prompt results.

For compatible Gemma 3 BF16 files, LTX reads just the input embedding rows
used by the prompt. With **Automatic** on Macs with 64 GB or more, the app
can also keep the video model and the connector that maps text to video and
audio features. Changing only the seed can then skip both loading stages.
For a new prompt, Automatic can read compatible Gemma 3 BF16 weights one
layer at a time while the video model stays loaded. The log shows “streaming
one layer at a time” when this mode is selected. On larger Macs the entire
encoder may fit in memory. Longer
clips, large adapters or other apps may leave less room for reuse.

Choose **Low Memory** to release these weights between jobs. Encoded prompts
can still be reused. No extra model files are written to disk.

### LTX-2.3 spatial upscaling

In **SDMLX LTX-2 Sampler → Advanced → resolution_mode**, choose how
the first pass reaches your requested resolution.

- **Half → Full (2×)** is the default. Older Half → Full workflows keep this setting.
- **2/3 → Full (1.5×)** gives the first pass more pixels. Use the
  [Lightricks 1.5× model](https://huggingface.co/Lightricks/LTX-2.3/blob/main/ltx-2.3-spatial-upscaler-x1.5-1.0.safetensors)
  in `models/latent_upscale_models`. The first pass rounds to a 32-pixel grid.
  The sampler trims any excess along the right or bottom before refinement.
- **Full** runs both distilled passes at full size without spatial upscaling.

For 704 × 1280, the first pass uses 352 × 640 at 2× and 480 × 864 at 1.5×.
For a precise 1.5× ratio, choose dimensions divisible by 96. Check the log
for the actual sizes, step counts, model filename and time spent in each phase.

### LTX refinement and manual sigmas

In **SDMLX LTX-2 Sampler → Advanced**, `refine_denoise` scales the noise
levels of the second pass. The default `1.0` keeps the standard curve.
At `0.5` every noise level is halved and the step count stays the same.
At `0` refinement is skipped. Both spatial modes still perform the
upscale. In **custom distilled**, setting `stage2_steps` to zero instead
runs a single full-resolution pass.

For a specific curve, add **Manual Sigmas** and connect its **SIGMAS**
output to `refine_sigmas`. For example, `0.77, 0.55, 0.29, 0` gives three
steps. Values decrease from left to right. LTX accepts values between
0 and 1. This connection overrides both `refine_denoise` and `stage2_steps`.
Disconnect it to restore the saved controls. For a custom first pass in
text or image to video, connect another **Manual Sigmas** to `sigmas`.
Pure Dev sampling has only one pass.

### LTX distillation strength

Select **custom distilled** in **SDMLX LTX-2 Sampler** and open **Advanced**.
For ordinary text or image to video, `stage1_distill_strength` controls the
first pass and `stage2_distill_strength` controls refinement. Each value
overrides the loader independently. Use `-1` for the loader strength or
`0` to skip that adapter for the pass. For example, with CondSafe loaded at
1.0, use `-1` and `0.4` to lower only the refinement strength.

Keep one external distillation LoRA enabled at a nonzero loader strength.
The sampler recognizes `distill`, `DMD` or `CondSafe` in its filename. Other
adapters retain their loader strengths. A LoRA merged into a checkpoint has
fixed strength. Keyframe interpolation keeps its own second-pass recipe.

### Continue an LTX shot

Connect **last_frame** on the first **SDMLX LTX-2 Sampler** to **image** on a second
**SDMLX LTX-2 Conditioning** node. Connect that conditioning node to the next sampler.
Use the same resolution and frame rate, and start with **image_strength** at 1.
The output is one full-resolution image taken directly from the decoded frames.
It carries no motion or audio history. Check the join for a repeated frame when
combining the clips.

### Upscale a video

In **SDMLX Create Video**, turn **Upscale** on and open **Advanced**. Choose
a model from `upscale_models` to use its native scale. For example, 2xNomosUni
(SPAN) doubles both width and height. Select **None** to use `upscale_by`
and `upscale_method` instead. With **Upscale** off, the node keeps the original
resolution even when a model is selected.

Upscaling happens after sampling, so **last_frame** keeps the sampler’s resolution.

### LTX live preview

The **SDMLX LTX-2 Sampler** enables `preview` by default. It shows a loop of up to eight frames sampled
across the clip. Add **SDMLX Live Preview** anywhere in the workflow for a larger view. No connection is needed.

Set the global preview method to **Auto** or **TAESD** to use the bundled LTX decoder.
Choose `latent2rgb` for a rough preview or **None** to turn previews off. The silent loop approximates
motion and leaves the final video’s frame rate and audio unchanged.

### Memory settings

**Automatic** keeps models loaded while enough memory is available and unloads the text encoder before
sampling when needed. **Low Memory** always unloads it before sampling to leave more room for other apps.
Macs with up to 48 GB also switch to tiled decoding sooner.

## Build from source

Use the matching source archive, extract it, and open Terminal in its top-level
folder. Use full Xcode with Swift 6, the Metal Toolchain
(`xcodebuild -downloadComponent MetalToolchain`) and Python 3 for the build
scripts. The installed app itself does not need Python.
Xcode fetches Swift packages on the first build. Build the app and disk image in `dist/` with

```sh
SIGN_ID=- UPDATE_REPO='' ./make-app.sh
```

For a beta build without a signing identity, use `./make-beta.sh` from a clean Git checkout. This creates a DMG, a source archive without Git history and a checksum file in `dist/beta/`. The script does not publish or upload files.

For server-only development, run `./build.sh`, then `./run.sh` and open [the local editor](http://127.0.0.1:8199).
The standalone server keeps data in `data/`.

| Path | Purpose |
|---|---|
| `Sources/SDXLEngine` | Model implementations in Swift and MLX |
| `Sources/ComfySwiftServer` | ComfyUI API, nodes, queue and downloads |
| `Sources/ComfySwiftApp` | Native Mac app |
| `Sources/ComfyStorage` | Shared data paths and preferences |
| `web` | Editor extensions |
| `Vendor` | ComfyUI frontend and node pack extensions |
| `Resources/models.json` | Model catalog generated by `Tools/model-catalog/build.py` |
| `Resources/sdmlx-templates` | Templates generated by `Tools/sdmlx-templates/build.py` |

For CPU testing set `COMFYSWIFT_DEVICE=cpu`. To override the memory policy set
`COMFY_SWIFT_MEMORY_ASSIST` to `low_memory`, `balanced` or `max_performance`.

## License

ComfyUI-S uses GPL-3.0. See [LICENSE](LICENSE) and [third-party notices](Tools/licenses/NOTICES.md).
The release includes the matching source archive and build scripts. The app also
contains a copy of this guide under **Show Package Contents → Contents → Resources**.
Open `licenses/NOTICES.md` there for third-party credits and license locations.
Downloaded models have separate terms. Check the model pages before you use
or redistribute weights, including converted checkpoints and LoRA merges.
