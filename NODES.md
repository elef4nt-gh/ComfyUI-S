# Built-in nodes

[ComfyUI-S](README.md) · 0.5.69 Beta · [SDMLX](#sdmlx) · [ComfyUI](#comfyui) · [Compatibility](#compatibility)

**Checking a workflow?** Press **⌘F** and paste the type of a missing node. In a saved workflow JSON, look for `type`. In an API prompt, look for `class_type`. You can also search by the name shown in the editor.

This list contains the 237 entries reported by the 0.5.69 server at `/object_info`. It includes aliases and older entries kept for existing workflows. Editor-only tools such as the Mask Editor are outside this count.

Matching a name is a first check. Available settings, supported models and behavior can differ. See [supported features](GUIDE.md#supported-features) for model coverage.

## SDMLX

**66 entries.** Tools for loading models, sampling, editing and saving results.

| Category | Display name | Workflow type |
|---|---|---|
| MOSS/AnyPaint | SDMLX MOSS AnyPaint Encode | `SDMLX_MOSSAnyPaintEncode` |
| MOSS/AnyPaint | SDMLX MOSS AnyPaint Model Patch | `SDMLX_MOSSAnyPaintModelPatch` |
| MOSS/AnyPaint | SDMLX MOSS AnyPaint Prepare | `SDMLX_MOSSAnyPaintPrepare` |
| SDMLX/Advanced | SDMLX FLUX.2 Klein Enhancer Advanced | `SDMLXFlux2KleinEnhancerAdvanced` |
| SDMLX/Advanced | SDMLX Scheduler | `SDMLX_LoraSchedule` |
| SDMLX/Conditioning | SDMLX CLIP Text Encode | `SDMLX_CLIPTextEncode` |
| SDMLX/Conditioning | SDMLX Conditioning Zero Out | `SDMLX_ConditioningZeroOut` |
| SDMLX/Conditioning | SDMLX Generate Prompt | `SDMLXTextGenerateQwen21` |
| SDMLX/Conditioning | SDMLX Krea 2 Identity Edit — Grounded Encode | `SDMLXKrea2EditGroundedEncode` |
| SDMLX/Conditioning | SDMLX Krea 2 Identity Edit — Source Patch | `SDMLXKrea2EditModelPatch` |
| SDMLX/Conditioning | SDMLX Krea 2 Ostris Edit — Model Patch | `SDMLXKrea2OstrisEditModelPatch` |
| SDMLX/Conditioning | SDMLX Krea 2 Ostris Edit — Text Encode | `SDMLXTextEncodeKrea2OstrisEdit` |
| SDMLX/Conditioning | SDMLX LTX FaceID | `SDMLXLTX2FaceID` |
| SDMLX/Conditioning | SDMLX LTX FaceID Conditioning | `SDMLXLTX2FaceIDConditioning` |
| SDMLX/Conditioning | SDMLX LTX-2 Conditioning | `SDMLX_LTX2Conditioning` |
| SDMLX/Conditioning | SDMLX LTX-2 Keyframe Conditioning | `SDMLXLTX2KeyframeConditioning` |
| SDMLX/Conditioning | SDMLX Reference Latent (FLUX.2 / FLUX 3) | `SDMLXFlux2ReferenceLatent` |
| SDMLX/Conditioning | SDMLX Text Encode Qwen Image 2.1 | `SDMLXQwen21Conditioning` |
| SDMLX/ControlNet | SDMLX Apply ControlNet | `SDMLX_ApplyControlNet` |
| SDMLX/ControlNet | SDMLX Canny | `SDMLX_Canny` |
| SDMLX/ControlNet | SDMLX ControlNet Union ProMax Loader | `SDMLX_ControlNetUnionLoader` |
| SDMLX/Image | SDMLX Create Video | `SDMLXCreateVideo` |
| SDMLX/Image | SDMLX Load Image Advanced | `SDMLX_LoadImageAdvanced` |
| SDMLX/Image | SDMLX Load Image Scale | `SDMLX_LoadImageScale` |
| SDMLX/Image | SDMLX Save Image | `SDMLX_SaveImage` |
| SDMLX/Image | SDMLX Scale To Megapixels (FLUX.2) | `SDMLXFlux2ScaleToMegapixels` |
| SDMLX/Inpaint | SDMLX Differential Diffusion | `SDMLX_DifferentialDiffusion` |
| SDMLX/Inpaint | SDMLX Inpaint Conditioning | `SDMLX_InpaintConditioning` |
| SDMLX/Inpaint | SDMLX Inpaint Detailer | `SDMLX_InpaintDetailer` |
| SDMLX/Inpaint | SDMLX MOSS Inpaint | `SDMLXMossInpaint` |
| SDMLX/Inpaint | SDMLX Qwen 2.1 Inpaint | `SDMLXQwen21Inpaint` |
| SDMLX/IPAdapter | SDMLX Apply IP-Adapter | `SDMLX_ApplyIPAdapter` |
| SDMLX/IPAdapter | SDMLX Apply IP-Adapter FaceID | `SDMLX_ApplyIPAdapterFaceID` |
| SDMLX/IPAdapter | SDMLX CLIP Vision Encode | `SDMLX_IPAdapterMLXCLIPVisionEncode` |
| SDMLX/IPAdapter | SDMLX CLIP Vision Loader | `SDMLX_CLIPVisionLoader` |
| SDMLX/IPAdapter | SDMLX FaceID AIO | `SDMLX_ApplyIPAdapterFaceIDAIO` |
| SDMLX/IPAdapter | SDMLX InsightFace Align Crop | `SDMLX_InsightFaceAlignCrop` |
| SDMLX/IPAdapter | SDMLX InsightFace Loader | `SDMLX_InsightFaceLoader` |
| SDMLX/IPAdapter | SDMLX IP-Adapter Loader | `SDMLX_IPAdapterLoader` |
| SDMLX/Latent | SDMLX Empty Latent Image (FLUX.2) | `SDMLXFlux2EmptyLatentImage` |
| SDMLX/Latent | SDMLX VAE Decode | `SDMLX_VAEDecode` |
| SDMLX/Latent | SDMLX VAE Encode | `SDMLX_VAEEncode` |
| SDMLX/Loaders | SDMLX CLIP Loader | `SDMLX_CLIPLoader` |
| SDMLX/Loaders | SDMLX Krea 2 Loader (deprecated) · Legacy | `SDMLXFluxNativeLoader` |
| SDMLX/Loaders | SDMLX LLM Loader | `SDMLX_LLMLoader` |
| SDMLX/Loaders | SDMLX Loader | `SDMLX_Loader` |
| SDMLX/Loaders | SDMLX Loader Universal | `SDMLX_CheckpointLoader` |
| SDMLX/Loaders | SDMLX MOSS Regional LoRA Loader | `SDMLX_MOSSRegionalLoraLoader` |
| SDMLX/Loaders | SDMLX Save Container | `SDMLX_SaveContainer` |
| SDMLX/Loaders | SDMLX VAE Loader | `SDMLX_VAELoader` |
| SDMLX/LoRA | SDMLX LoRA Loader | `SDMLX_LoraLoader` |
| SDMLX/LoRA | SDMLX Multi LoRA Loader | `SDMLX_MultiLoraLoader` |
| SDMLX/Mask | SDMLX Gaussian Blur Mask | `SDMLX_GaussianBlurMask` |
| SDMLX/Mask | SDMLX Mask Crop | `SDMLX_MaskCrop` |
| SDMLX/Sampling | SDMLX FLUX.2 Klein Enhanced Edit Sampler | `SDMLXFlux2KleinEnhancedEditSampler` |
| SDMLX/Sampling | SDMLX KSampler | `SDMLX_KSampler` |
| SDMLX/Sampling | SDMLX KSampler (FLUX.2-klein) | `SDMLXFlux2KleinKSampler` |
| SDMLX/Sampling | SDMLX KSampler Advanced | `SDMLX_KSamplerAdvanced` |
| SDMLX/Sampling | SDMLX LTX-2 Sampler | `SDMLXLTX2Sampler` |
| SDMLX/Sampling | SDMLX Sampler-Zoo | `SDMLX_SamplerZoo` |
| SDMLX/Upscale | SDMLX Hires Fix | `SDMLX_HiresFix` |
| SDMLX/Upscale | SDMLX Tiled Upscale | `SDMLX_TiledUpscale` |
| SDMLX/Utilities | SDMLX Load Prompt | `SDMLX_LoadPrompt` |
| SDMLX/Utilities | SDMLX Number Picker | `SDMLX_NumberPicker` |
| SDMLX/Utilities | SDMLX Prompt Switcher | `SDMLX_PromptSlotSwitcher` |
| SDMLX/Video | SDMLX RIFE Frame Interpolate (MLX) | `SDMLXRIFEFrameInterpolate` |

[Back to the list](#built-in-nodes) · [README](README.md)

## ComfyUI

**101 entries.** Familiar ComfyUI node types available in the Swift engine.

| Category | Display name | Workflow type |
|---|---|---|
| advanced/conditioning/flux | Edit Model Reference Method | `FluxKontextMultiReferenceLatentMethod` |
| advanced/guidance | CFGNorm · Experimental | `CFGNorm` |
| advanced/guidance | SkipLayerGuidanceDiTSimple · Experimental | `SkipLayerGuidanceDiTSimple` |
| experimental | Differential Diffusion · Experimental | `DifferentialDiffusion` |
| image | Compare Images | `ImageCompare` |
| image | Empty Image | `EmptyImage` |
| image | Get Image Size | `GetImageSize` |
| image | Load Image | `LoadImage` |
| image | Preview Image | `PreviewImage` |
| image | Save Image | `SaveImage` |
| image | Save Image (Advanced) | `SaveImageAdvanced` |
| image/batch | Batch Images (DEPRECATED) · Legacy | `ImageBatch` |
| image/batch | Get Image from Batch | `ImageFromBatch` |
| image/color | Invert Image Colors | `ImageInvert` |
| image/compositing | Image Composite Masked | `ImageCompositeMasked` |
| image/filters | Blend Images | `ImageBlend` |
| image/mask | Combine Masks | `MaskComposite` |
| image/mask | Convert Image to Mask | `ImageToMask` |
| image/mask | Convert Mask to Image | `MaskToImage` |
| image/mask | Create Solid Mask | `SolidMask` |
| image/mask | Feather Mask | `FeatherMask` |
| image/mask | Grow Mask | `GrowMask` |
| image/mask | Invert Mask | `InvertMask` |
| image/mask | Preview Mask | `MaskPreview` |
| image/mask | Threshold Mask | `ThresholdMask` |
| image/postprocessing | Ideogram 4.6 Snapback | `Ideogram46Snapback` |
| image/transform | Crop Image (DEPRECATED) · Legacy | `ImageCrop` |
| image/transform | Flip Image | `ImageFlip` |
| image/transform | Pad Image for Outpainting | `ImagePadForOutpaint` |
| image/transform | Resize Image/Mask | `ResizeImageMaskNode` |
| image/upscaling | Scale Image to Max Dimension | `ImageScaleToMaxDimension` |
| image/upscaling | Scale Image to Total Pixels | `ImageScaleToTotalPixels` |
| image/upscaling | Upscale Image | `ImageScale` |
| image/upscaling | Upscale Image (using Model) | `ImageUpscaleWithModel` |
| image/upscaling | Upscale Image By | `ImageScaleBy` |
| image/video | Create Video | `CreateVideo` |
| image/video | Save Video | `SaveVideo` |
| latent | Empty Latent Image | `EmptyLatentImage` |
| model/conditioning | CLIP Set Last Layer | `CLIPSetLastLayer` |
| model/conditioning | CLIP Text Encode (Prompt) | `CLIPTextEncode` |
| model/conditioning | InpaintModelConditioning | `InpaintModelConditioning` |
| model/conditioning | Set Reference Latent | `ReferenceLatent` |
| model/conditioning | Set Reference Multi Latent | `ReferenceMultiLatent` |
| model/conditioning/controlnet | Apply ControlNet | `ControlNetApplyAdvanced` |
| model/conditioning/controlnet | Set Union ControlNet Type | `SetUnionControlNetType` |
| model/conditioning/minimax | MiniMax H3 Image Conditioning | `MiniMaxH3ImageConditioning` |
| model/conditioning/moss_image | MOSS-Image Color/Depth Control · Experimental | `MOSSImageControl` |
| model/conditioning/moss_image | MOSS-Image Layout Prompt · Experimental | `MOSSImageLayoutPrompt` |
| model/conditioning/moss_image | Text Encode MOSS-Image Edit · Experimental | `TextEncodeMOSSImageEdit` |
| model/conditioning/qwen image | Qwen Image 2.1 Cache · Experimental | `QwenImage21Cache` |
| model/conditioning/qwen image | Text Encode Qwen Image 2.1 | `TextEncodeQwenImage21` |
| model/conditioning/qwen image | Text Encode Qwen Image Edit Plus | `TextEncodeQwenImageEditPlus` |
| model/conditioning/transform | Conditioning Zero Out | `ConditioningZeroOut` |
| model/latent | Set Latent Noise Mask | `SetLatentNoiseMask` |
| model/latent | Upscale Latent By | `LatentUpscaleBy` |
| model/latent | VAE Decode | `VAEDecode` |
| model/latent | VAE Encode | `VAEEncode` |
| model/latent | VAE Encode (for Inpainting) | `VAEEncodeForInpaint` |
| model/latent/batch | Repeat Latent Batch | `RepeatLatentBatch` |
| model/latent/flux | Empty Flux 2 Latent | `EmptyFlux2LatentImage` |
| model/latent/stable diffusion | EmptySD3LatentImage | `EmptySD3LatentImage` |
| model/loaders | Load Checkpoint | `CheckpointLoaderSimple` |
| model/loaders | Load CLIP | `CLIPLoader` |
| model/loaders | Load ControlNet Model | `ControlNetLoader` |
| model/loaders | Load Diffusion Model | `UNETLoader` |
| model/loaders | Load LoRA | `LoraLoaderModelOnly` |
| model/loaders | Load LoRA (Model and CLIP) | `LoraLoader` |
| model/loaders | Load Model Patch · Experimental | `ModelPatchLoader` |
| model/loaders | Load Upscale Model | `UpscaleModelLoader` |
| model/loaders | Load VAE | `VAELoader` |
| model/patch | Apply Fun ControlNet · Experimental | `ZImageFunControlnet` |
| model/patch | ModelSamplingAuraFlow | `ModelSamplingAuraFlow` |
| model/patch/flux | ModelSamplingFlux | `ModelSamplingFlux` |
| model/patch/stable diffusion | ModelSamplingSD3 | `ModelSamplingSD3` |
| model/sampling | KSampler | `KSampler` |
| model/sampling | KSampler (Advanced) | `KSamplerAdvanced` |
| model/sampling/custom | SamplerCustomAdvanced | `SamplerCustomAdvanced` |
| model/sampling/guiders | Basic Guider | `BasicGuider` |
| model/sampling/guiders | CFG Guider | `CFGGuider` |
| model/sampling/noise | DisableNoise | `DisableNoise` |
| model/sampling/noise | RandomNoise | `RandomNoise` |
| model/sampling/samplers | KSamplerSelect | `KSamplerSelect` |
| model/sampling/schedulers | BasicScheduler | `BasicScheduler` |
| model/sampling/schedulers | Flux2Scheduler | `Flux2Scheduler` |
| model/sampling/schedulers | Ideogram 4 Scheduler | `Ideogram4Scheduler` |
| model/sampling/sigmas | Manual Sigmas | `ManualSigmas` |
| text | Concatenate Text | `StringConcatenate` |
| text | Generate Text | `TextGenerateV2` |
| text | Ideogram 4.6 Magic Prompt | `Ideogram46MagicPrompt` |
| text | Replace Text | `StringReplace` |
| text | Save Text | `SaveText` |
| text | Trim Text | `StringTrim` |
| utilities | Create Bounding Boxes · Experimental | `CreateBoundingBoxes` |
| utilities | Preview as Text | `PreviewAny` |
| utilities | Resolution Selector | `ResolutionSelector` |
| utilities/logic | If/Else Switch · Experimental | `ComfySwitchNode` |
| utilities/primitive | Boolean | `PrimitiveBoolean` |
| utilities/primitive | Float | `PrimitiveFloat` |
| utilities/primitive | Int | `PrimitiveInt` |
| utilities/primitive | Text | `PrimitiveString` |
| utilities/primitive | Text (Multiline) | `PrimitiveStringMultiline` |

[Back to the list](#built-in-nodes) · [README](README.md)

## Compatibility

**70 entries.** Selected node types from community workflows. The source group identifies the workflow format. Each group covers only the entries listed below. Python plug-ins cannot be installed in this beta.

| Source group | Display name | Workflow type |
|---|---|---|
| ComfyUI-Crystools | 🪛 Switch any | `Switch any [Crystools]` |
| ComfyUI-Crystools | 🪛 Switch conditioning | `Switch conditioning [Crystools]` |
| ComfyUI-Crystools | 🪛 Switch from any | `Switch from any [Crystools]` |
| ComfyUI-Crystools | 🪛 Switch image | `Switch image [Crystools]` |
| ComfyUI-Crystools | 🪛 Switch latent | `Switch latent [Crystools]` |
| ComfyUI-Crystools | 🪛 Switch mask | `Switch mask [Crystools]` |
| ComfyUI-Crystools | 🪛 Switch string | `Switch string [Crystools]` |
| comfyui-easy-use | Any Index Switch | `easy anythingIndexSwitch` |
| comfyui-easy-use | Clean VRAM Used | `easy cleanGpuUsed` |
| comfyui-easy-use | Conditioning Index Switch | `easy conditioningIndexSwitch` |
| comfyui-easy-use | easy promptConcat | `easy promptConcat` |
| comfyui-easy-use | easy promptReplace | `easy promptReplace` |
| comfyui-easy-use | EasySeed | `easy seed` |
| comfyui-easy-use | Image Index Switch | `easy imageIndexSwitch` |
| comfyui-easy-use | Image Scale Down | `easy imageScaleDown` |
| comfyui-easy-use | Image Scale Down By | `easy imageScaleDownBy` |
| comfyui-easy-use | Image Scale Down To Size | `easy imageScaleDownToSize` |
| comfyui-easy-use | Image Switch | `easy imageSwitch` |
| comfyui-easy-use | Show Any | `easy showAnything` |
| comfyui-easy-use | Text Index Switch | `easy textIndexSwitch` |
| comfyui-easy-use | Text Switch | `easy textSwitch` |
| ComfyUI-GGUF | CLIPLoader (GGUF) | `CLIPLoaderGGUF` |
| ComfyUI-GGUF | Unet Loader (GGUF) | `UnetLoaderGGUF` |
| ComfyUI-GGUF | Unet Loader (GGUF/Advanced) | `UnetLoaderGGUFAdvanced` |
| comfyui-inpaint-cropandstitch | ✂️ Inpaint Crop (Improved) | `InpaintCropImproved` |
| comfyui-inpaint-cropandstitch | ✂️ Inpaint Stitch (Improved) | `InpaintStitchImproved` |
| comfyui-kjnodes | Color Match · Legacy | `ColorMatch` |
| comfyui-kjnodes | Float Constant | `FloatConstant` |
| comfyui-kjnodes | Get Image Size & Count | `GetImageSizeAndCount` |
| comfyui-kjnodes | Grow Mask With Blur | `GrowMaskWithBlur` |
| comfyui-kjnodes | INT Constant | `INTConstant` |
| comfyui-kjnodes | Lazy Switch KJ | `LazySwitchKJ` |
| comfyui-kjnodes | Resize Image v2 | `ImageResizeKJv2` |
| comfyui-kjnodes | String Constant | `StringConstant` |
| comfyui-kjnodes | String Constant Multiline | `StringConstantMultiline` |
| ComfyUI-Krea2-Control | Krea2 Control Apply | `Krea2ControlApply` |
| ComfyUI-Krea2-Control | Krea2 Control Image Encode | `Krea2ControlImageEncode` |
| ComfyUI-Krea2-Control | Krea2 Control LoRA Loader | `Krea2ControlLoRALoader` |
| ComfyUI-Krea2-Ostris-Edit | Krea2 Ostris Edit Model Patch | `Krea2OstrisEditModelPatch` |
| ComfyUI-Krea2-Ostris-Edit | Text Encode Krea2 Ostris Edit | `TextEncodeKrea2OstrisEdit` |
| comfyui-krea2edit | Krea2 Edit (grounded encode) | `Krea2EditGroundedEncode` |
| comfyui-krea2edit | Krea2 Edit (source patch) | `Krea2EditModelPatch` |
| ComfyUI-VideoHelperSuite | Select Every Nth Image 🎥🅥🅗🅢 | `VHS_SelectEveryNthImage` |
| ComfyUI-VideoHelperSuite | Video Combine 🎥🅥🅗🅢 | `VHS_VideoCombine` |
| comfyui_essentials | 🔧 Empty Latent Size Picker | `SDXLEmptyLatentSizePicker+` |
| comfyui_essentials | 🔧 Mask Blur | `MaskBlur+` |
| comfyui_essentials | 🔧 Mask Bounding Box | `MaskBoundingBox+` |
| comfyui_essentials | 🔧 Mask Fix | `MaskFix+` |
| comfyui_essentials | 🔧 Mask Preview | `MaskPreview+` |
| comfyui_essentials | 🔧 Simple Math | `SimpleMath+` |
| krea2-anypaint | Krea 2 AnyPaint Encode | `Krea2AnyPaintEncode` |
| krea2-anypaint | Krea 2 AnyPaint Model Patch | `Krea2AnyPaintModelPatch` |
| krea2-anypaint | Krea 2 AnyPaint Prepare | `Krea2AnyPaintPrepare` |
| rgthree-comfy | Any Switch (rgthree) | `Any Switch (rgthree)` |
| rgthree-comfy | Context (rgthree) | `Context (rgthree)` |
| rgthree-comfy | Context Big (rgthree) | `Context Big (rgthree)` |
| rgthree-comfy | Context Merge (rgthree) | `Context Merge (rgthree)` |
| rgthree-comfy | Context Merge Big (rgthree) | `Context Merge Big (rgthree)` |
| rgthree-comfy | Context Switch (rgthree) | `Context Switch (rgthree)` |
| rgthree-comfy | Context Switch Big (rgthree) | `Context Switch Big (rgthree)` |
| rgthree-comfy | Display Any (rgthree) | `Display Any (rgthree)` |
| rgthree-comfy | Display Int (rgthree) | `Display Int (rgthree)` |
| rgthree-comfy | Image Comparer (rgthree) | `Image Comparer (rgthree)` |
| rgthree-comfy | Image or Latent Size (rgthree) | `Image or Latent Size (rgthree)` |
| rgthree-comfy | Image Resize (rgthree) | `Image Resize (rgthree)` |
| rgthree-comfy | KSampler Config (rgthree) | `KSampler Config (rgthree)` |
| rgthree-comfy | Lora Loader Stack (rgthree) | `Lora Loader Stack (rgthree)` |
| rgthree-comfy | Power Lora Loader (rgthree) | `Power Lora Loader (rgthree)` |
| rgthree-comfy | SDXL Empty Latent Image (rgthree) | `SDXL Empty Latent Image (rgthree)` |
| rgthree-comfy | Seed (rgthree) | `Seed (rgthree)` |

[Back to the list](#built-in-nodes) · [README](README.md)
