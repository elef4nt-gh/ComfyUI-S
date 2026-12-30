# ComfyUI-S 0.5.69 · Beta

30 December 2026 · Apple Silicon · macOS 14 or later

Use the [installation guide](GUIDE.md#installing-the-beta) to verify the disk image and install the app. Quit the previous version before replacing it. Keep a backup of your workflows. The app uses an ad hoc signature and has no automatic update feed in this build.

## Changes in 0.5.69

- Pin folders in the Mac app with **+** in the image or prompt browser. Both browsers share these tabs and open files in place. Removing a tab keeps the files.

## Changes in 0.5.68

- SDMLX Load Image Scale combines the megapixel value and the Scale to MP switch in one row when space permits. Turning scaling off preserves the value.
- All three image loaders remember the original image and folder after a mask edit. The workflow still uses the saved composite.
- Thanks to @avianto for [PR #1](https://github.com/elef4nt-gh/ComfyUI-S/pull/1), including fixes for workflow renames, download resumption, reconnects, model file handling and audio export.

## Changes in 0.5.67

- LTX 2.3 can read Gemma 3 BF16 one layer at a time on Macs with 64 GB or more in Automatic mode. This lets the video model stay loaded across prompt changes when memory permits.

## Changes in 0.5.66

- SDMLX Mask Crop now passes the original image through when the mask is empty or disconnected, in both **bounding box** and **mask only** modes. It returns an empty mask at full image size and the full image bounds starting at (0, 0).

## Changes in 0.5.65

- Qwen 4 can use multi-token prediction (MTP) with large images and long prompts. The output limit no longer disables it.
- Generate Prompt and Generate Text both apply the MTP setting. The log shows vision time, time to first token, decoding speed and the share of checked proposals accepted by Qwen 4.

## Changes in 0.5.64

- With **keep_model_loaded** enabled, the server can request Metal residency for the prompt model on macOS 15 or later to reduce memory compression between runs. The request is limited by the memory budget and ends when the model is released.

## Changes in 0.5.63

- SDMLX Generate Prompt and Generate Text have an optional **keep_model_loaded** switch under **Advanced**. It keeps one language model available across image renders while memory permits. The switch is off by default.
- The server log shows when a prompt generator is retained, reused or unloaded.

## Changes in 0.5.62

- The app uses the English SDXL starter workflow for the default workflow request.
- Model discovery checks the ComfyUI Desktop configuration and the standard ComfyUI and ComfyUI-Shared folders. Additional model folders can be selected in Settings.
- The release omits unused test workflows and removes embedded metadata from sample media.

## Changes in the sixth candidate

- Hires Fix uses the selected sampler and scheduler across model families. The Krea 2 Turbo modes remain available in Tiled Upscale and Inpaint Detailer.
- The guide includes screenshots of the image and prompt browsers and the Mask Editor, plus suggested Krea 2 settings for upscaling and inpainting.

## Changes in the fifth candidate

- Load Image, SDMLX Load Image Scale and SDMLX Load Image Advanced now read folder contents on demand. Opening a workflow loads its selected images directly, even with a large library on an external drive.
- All three loaders share recent folder lists in memory. Press **R** to refresh the lists on the next visit. Search includes subfolders.
- For folders with more than 500 images, the dropdown opens the image browser with search and paged previews.

## Changes in the fourth candidate

- LTX 2.3 reads only the needed input embeddings from compatible Gemma 3 BF16 models.
- Automatic memory management can reuse LTX 2.3 weights across jobs on Macs with at least 64 GB. A seed change can skip reloading the video model. Low Memory releases the weights between jobs.
- The LTX log shows which weights the app keeps for the next job.

## Changes in the third candidate

- Fresh installations use `~/ComfyUI-Shared/input` and `~/ComfyUI-Shared/output`. Existing files and previously selected folders stay in place.
- Load Prompt and Load Image now share the **Input** and **Output** tabs. Browse any subfolder for prompts or choose **Open file…** to load a file from elsewhere.

## Earlier beta changes

- SDXL FaceID and ControlNet keep the requested model names while files download. You can run the open template when the download finishes.
- The 52 templates use the integrated image browser for image inputs and live previews for final PNGs. Krea 2 Identity Edit uses the V2 adapter. FLUX.2 Klein 9B and LTX 2.3 handle more existing model layouts.
- The mask editor separates layer selection from visibility and keeps the eraser active across layers. It adds a magnifying eyedropper, saved colors and native Mac sliders.
- Control-Tab switches workflows. A single **R** refreshes model menus. The image browser follows linked folders. Image Compare keeps the executed images visible when later previews arrive.
- The Model Converter supports Qwen Image 2.1 Turbo merges. The sampler improves LoRA handling for Qwen and Krea 2 and preserves MOSS speed patches on ConvRot models.
- Stop checks for cancellation more frequently. Work already submitted to the GPU can still take time to finish.
- PNG and MP4 have independent metadata preferences. Drag an MP4 with an embedded workflow onto the canvas to restore it. Check the [privacy settings](GUIDE.md#app-data-and-privacy) before sharing files.

## Test coverage and limits

The M1 Max and M5 Max test machines each had 64 GB of unified memory. All 52 templates opened in the 0.5.57 editor. All 52 have produced output on the M1 across several builds. Some checks used smaller images or shorter clips. The 0.5.57 render checks included SDXL FaceID, SDXL ControlNet and MiniMax H3 at their template resolutions, plus a short LTX video with audio.

The catalog checks file references and download checksums where available. Host availability and model access can change. Some downloads require an account or approval from the model publisher. Python custom nodes are unsupported.

For a reproducible report, include the app version, chip, memory, macOS version, template name, steps and expected result. Remove personal paths, prompts and private images before sharing a workflow, log or screenshot.
