// The nodes this server offers. Names, inputs and outputs match SDMLX and ComfyUI core,
// so saved workflows that only use these nodes load and run unchanged.

import Foundation
import MLX
import ModelConversion
import SDXLEngine

/// A loaded SDXL package plus the LoRAs that apply to it on this path through the graph.
struct ModelRef {
    let model: SDXLModel
    var unetLoRAs: [LoRASpec] = []
    var clipLoRAs: [LoRASpec] = []
    /// Differential Diffusion strength (nil = off)
    var differential: Double?
    /// CLIPSetLastLayer (nil = model default)
    var clipLayer: Int?
    /// IP-Adapters (Apply IP-Adapter / FaceID), in the order they were applied
    var ipAdapters: [IPAdapterPatch] = []
}

indirect enum Value {
    case model(ModelRef)  // also used for mlx_clip and mlx_vae (one SDXL package holds all three)
    case conditioning(SDXLConditioning)
    case latent(SDXLLatent)
    case images(SDXLImages)
    case mask(MLXArray)
    case flow(FlowRef)  // MOSS / Qwen 2.1 / Z-Image model (sdmlx_model / MODEL; with its own VAE for SDMLX packages)
    case flowVAE(FlowVAE)  // VAELoader for a flow family
    case int(Int)
    case float(Double)
    case flowClip(FlowTextEncoding)  // MOSS / Qwen 2.1 text encoder (mlx_clip)
    case flowConditioning(MLXArray, family: String, refs: [MLXArray] = [], info: FlowPromptInfo? = nil)  // text hidden states [1, T, D]; reference latents (model space)
    case mossInpaint(MossInpaintSetup)  // model_inpaint_patch of the Inpaint Detailer
    case qwen21Inpaint(Qwen21InpaintSetup)  // qwen_setup of the Inpaint Detailer
    case sigmas([Float])  // SIGMAS (custom sampling)
    case guider(FlowRef, positive: Value?, negative: Value?, cfg: Double)  // GUIDER
    case flowLatent(MLXArray, family: String, mask: MLXArray? = nil)  // [B, C, H/f, W/f]; mask [1, H, W] = repaint
    case string(String)
    case data(Any)  // ARRAY / BOUNDING_BOX: plain JSON values
    case ltxModel(LTX2Model, loras: [LoRASpec], face: LTXFace?)  // LTX-2.3 package (sdmlx_model / mlx_vae); compact FaceID
    case ltxClip(URL)  // Gemma 3 directory (mlx_clip type ltx2)
    case ltxText(String, gemma: URL)  // prompt; encoded by the sampler with the package's connector
    case ltxPlan(LTXPlan)  // SDMLX_LTX2Conditioning latent: geometry + optional start image
    case audio(MLXArray, sampleRate: Int)  // AUDIO: [C, N] in [-1, 1]
    case video(LTX2Video)  // VIDEO
    case stitcher([InpaintStitch])
    case schedule(StrengthSchedule)  // sdmlx_schedule
    case controlNet(SDXLControlNet, types: [Int])  // mlx_controlnet / CONTROL_NET; Union types set by SetUnionControlNetType
    case modelPatch(FlowControlNet)  // MODEL_PATCH: Fun ControlNet
    case ipAdapter(IPAdapter)
    case clipVision(CLIPVision)
    case clipVisionOutput(CLIPVisionOutput)
    case insightFace(ArcFace)
    case context([String: Value])  // rgthree CONTEXT  // Inpaint Crop & Stitch STITCHER (one per batch image)
}

struct LTXPlan {
    var width: Int, height: Int, frames: Int, fps: Double
    var image: MLXArray?  // uint8 [H, W, 3]
    var strength: Float
    var keyframes: [LTX2Model.Keyframe] = []
    /// SDMLX LTX FaceID Conditioning
    var face: LTXFace?
}

/// A flow model plus the per-graph options of ModelSampling / Skip Layer Guidance nodes.
struct FlowRef {
    let model: FlowImageModel
    var guidance = FlowGuidance()
    var loras: [LoRASpec] = []
    /// SDMLX MOSS AnyPaint Model Patch (its kv_cache); nil = not connected
    var anyPaintCache: Bool?
    /// SDMLX Krea 2 reference patch (Ostris / Identity Edit)
    var krea2Plan: Krea2Plan?
    /// Krea 2 control LoRA and its control image
    var krea2Control: Krea2ControlSetup?
}

struct Krea2Plan {
    enum Mode { case ostrisJoint, ostrisCached, identity, anyPaintJoint, anyPaintCached }
    var mode: Mode
    var images: [SDXLImages] = []
    var vae: Value?
    var latents: [MLXArray] = []
    var fit = true
    var boost: Double = 1, boostA: Double = 1
    var placement = Krea2References.Placement.aligned, placementA = Krea2References.Placement.aligned
    var mask: MLXArray?

    /// Engine references for a target of `width`×`height` pixels; conditioning references for the Ostris modes.
    func references(conditionRefs: [MLXArray], width: Int, height: Int) throws -> Krea2References? {
        switch mode {
        case .ostrisJoint, .ostrisCached:
            if conditionRefs.isEmpty { return nil }
            return Krea2References(latents: conditionRefs, mode: mode == .ostrisCached ? .cached : .timestepZero)
        case .anyPaintJoint, .anyPaintCached:
            if conditionRefs.isEmpty { return nil }
            var r = Krea2References(latents: conditionRefs, mode: mode == .anyPaintCached ? .cached : .timestepZero)
            r.registered = true
            return r
        case .identity:
            var lats: [MLXArray] = []
            var centered = false
            if !images.isEmpty, let vae {
                for img in images {
                    let fitted = krea2FitPixels(img, height: height, width: width, fit: fit)
                    guard let (z, _) = try flowEncode(fitted, vae: vae) else { throw NodeError("Identity Edit: the VAE is incompatible with Krea 2.") }
                    lats.append(z[0 ..< 1])
                }
                centered = fit
            } else {
                lats = latents.map { krea2FitLatent($0, height: height / 8, width: width / 8) }
            }
            var r = Krea2References(latents: lats, mode: .identity)
            r.centered = centered
            r.boost = Float(boost); r.boostA = Float(boostA); r.boostMask = mask
            r.placement = placement; r.placementA = placementA
            return r
        }
    }
}

/// SDMLX Identity Edit FIT (or legacy crop) in pixels before VAE encoding.
func krea2FitPixels(_ img: SDXLImages, height: Int, width: Int, fit: Bool) -> SDXLImages {
    let ih = Double(img.height), iw = Double(img.width)
    var scale = min(Double(height) / ih, Double(width) / iw)
    let near = ih * scale >= Double(height) * 0.92 && iw * scale >= Double(width) * 0.92
    var nh = height, nw = width
    if !fit || near {
        scale = max(Double(height) / ih, Double(width) / iw)
    } else {
        nh = min(max(16, Int(ih * scale) / 16 * 16), max(16, height / 16 * 16))
        nw = min(max(16, Int(iw * scale) / 16 * 16), max(16, width / 16 * 16))
    }
    let ch = min(img.height, max(1, Int((Double(nh) / scale).rounded()))), cw = min(img.width, max(1, Int((Double(nw) / scale).rounded())))
    let y = (img.height - ch) / 2, x = (img.width - cw) / 2
    let cropped = SDXLImages(pixels: img.pixels[0 ..< 1, y ..< y + ch, x ..< x + cw])
    return cropped.resized(width: nw, height: nh)
}

/// Centre crop to the target aspect, then bilinear to the latent grid (SDMLX fit_latent).
func krea2FitLatent(_ l: MLXArray, height: Int, width: Int) -> MLXArray {
    let sh = l.dim(2), sw = l.dim(3)
    if sh == height && sw == width { return l[0 ..< 1] }
    let scale = max(Double(height) / Double(sh), Double(width) / Double(sw))
    let ch = min(sh, Int((Double(height) / scale).rounded())), cw = min(sw, Int((Double(width) / scale).rounded()))
    let y = (sh - ch) / 2, x = (sw - cw) / 2
    let c = l[0 ..< 1, 0..., y ..< y + ch, x ..< x + cw][0].transposed(1, 2, 0)  // [h, w, C]
    return Qwen3VLVision.bilinear(c.asType(.float32), height: height, width: width).transposed(2, 0, 1).expandedDimensions(axis: 0)
}

/// LoRA loaders on a flow model: the LoRAs ride along with the model reference (clip LoRAs are not supported yet).
func flowLoRAResult(_ inputs: [String: Any], _ specs: [LoRASpec], clipKey: String?) -> NodeResult? {
    if case .ltxModel(let m, let l, let face)? = inputs["sdmlx_model"] as? Value {
        return NodeResult(outputs: [.ltxModel(m, loras: l + specs, face: face)] + (clipKey.map { [inputs[$0] as? Value] } ?? []))
    }
    guard var ref = flowInput(inputs, "sdmlx_model") ?? flowInput(inputs, "model") else { return nil }
    ref.loras += specs
    var outs: [Value?] = [.flow(ref)]
    if let clipKey { outs.append(inputs[clipKey] as? Value) }
    return NodeResult(outputs: outs)
}

struct NodeError: Error, LocalizedError {
    let message: String
    var errorDescription: String? { message }
    init(_ m: String) { message = m }
}

struct NodeContext {
    let embedPNGMetadata: Bool
    let videoTags: [String: String]
    let promptId: String
    let nodeId: String
    let prompt: JSON
    let extraData: JSON
    let env: Environment
    /// Reports sampler progress; returns false when the user pressed cancel.
    var progress: (Int, Int) -> Bool
    /// Sends a live preview (JPEG or animated GIF) to the browser, shown on this node.
    let preview: (Data) -> Void
    /// 🍏 SDMLX Save Image nodes downstream with preview on: they show this node's previews too (see livePreview).
    var previewTargets: [String] = []
    var previewMethod = "latent2rgb"
    var previewArea = "full_image"
    var routedPreview: (Data) -> Void = { _ in }
    /// set by detailers: previews for save nodes show the whole picture, not only the sampled crop
    let previewPlacement = PreviewPlacementBox()
    /// Output slots of this node that some other node consumes.
    let usedOutputs: Set<Int>
}

struct NodeResult {
    var outputs: [Value?]
    var ui: JSON? = nil
}

struct NodeDef {
    var name: String
    var displayName: String
    var category: String
    var pythonModule: String
    var description: String = ""
    let required: [(String, [Any])]
    var optional: [(String, [Any])] = []
    var hidden: [(String, String)] = []
    let outputs: [String]
    let outputNames: [String]
    var outputNode = false
    /// Inputs whose combo values are not checked strictly (file names that may appear later).
    var looseCombos: Set<String> = []
    /// The actual model menus, excluding unrelated strings such as prompts and input images.
    var modelChoices: [String: [String]] = [:]
    /// CLIP menu labels include a family prefix that is not part of the package path.
    var textEncoderConfigs: [String: URL] = [:]
    /// Required widgets that may be missing in API prompts (added later); the node falls back to its default.
    var defaultedInputs: Set<String> = []
    /// ComfyUI "deprecated": hidden from the node search, old workflows still load
    var deprecated = false
    /// Lazy inputs (ComfyUI "lazy"): after `input` is resolved, the returned inputs are not evaluated.
    var lazyOn: (input: String, skip: (Any?) -> Set<String>)? = nil
    /// Exact ComfyUI object_info entry (core nodes); file lists are filled in at runtime.
    var infoOverride: JSON? = nil
    /// The same entry as raw JSON text: object key order matters to the frontend (dynamic combos), and Swift
    /// dictionaries do not keep it.
    var infoRaw: String? = nil
    var run: (_ inputs: [String: Any], _ ctx: NodeContext) throws -> NodeResult

    var info: JSON {
        if let infoOverride { return infoOverride }
        var input: JSON = ["required": Dictionary(uniqueKeysWithValues: required.map { ($0.0, comfyTyped($0.0, $0.1) as Any) })]
        var order: JSON = ["required": required.map(\.0)]
        if !optional.isEmpty {
            input["optional"] = Dictionary(uniqueKeysWithValues: optional.map { ($0.0, comfyTyped($0.0, $0.1) as Any) })
            order["optional"] = optional.map(\.0)
        }
        if !hidden.isEmpty {
            input["hidden"] = Dictionary(uniqueKeysWithValues: hidden.map { ($0.0, $0.1 as Any) })
            order["hidden"] = hidden.map(\.0)
        }
        return [
            "input": input, "input_order": order, "is_input_list": false,
            "output": outputs.map(comfyType), "output_is_list": outputs.map { _ in false },
            "output_name": zip(outputs, outputNames).map { $0 == $1 && comfyType($0) != $0 ? comfyType($0) : $1 },
            "name": name, "display_name": displayName, "description": description,
            "python_module": pythonModule, "category": category, "output_node": outputNode,
            "has_intermediate_output": false, "deprecated": deprecated, "experimental": false, "api_node": false,
        ]
    }
}

/// The SDMLX connection types carry ComfyUI's names: in ComfyUI-S everything runs on the same engine, so an SDMLX
/// loader connects to ComfyUI nodes and the other way round. Only the published types change; workflows keep their
/// input names (mlx_model …), which get ComfyUI's label.
let comfyTypeNames = ["sdmlx_model": "MODEL", "mlx_clip": "CLIP", "mlx_vae": "VAE", "mlx_conditioning": "CONDITIONING",
                      "mlx_latent": "LATENT", "mlx_controlnet": "CONTROL_NET"]
let comfyInputLabels = ["mlx_model": "model", "sdmlx_model": "model", "mlx_clip": "clip", "mlx_vae": "vae",
                        "mlx_latent": "latent", "mlx_controlnet": "control_net"]

func comfyType(_ t: String) -> String {
    var seen = Set<String>()
    return t.split(separator: ",").map { comfyTypeNames[String($0)] ?? String($0) }.filter { seen.insert($0).inserted }.joined(separator: ",")
}

/// Input spec with the ComfyUI type (and label for the old SDMLX input names)
func comfyTyped(_ name: String, _ spec: [Any]) -> [Any] {
    guard let t = spec.first as? String, comfyType(t) != t else { return spec }
    var s = spec
    s[0] = comfyType(t)
    if let label = comfyInputLabels[name] {
        var o = s.count > 1 ? (s[1] as? JSON ?? [:]) : [:]
        if o["display_name"] == nil { o["display_name"] = label }
        if s.count > 1 { s[1] = o } else { s.append(o) }
    }
    return s
}

let seedMax = NSNumber(value: UInt64.max)
let multiLoRASlots = 12

// All three image combos fetch their folder on interaction. A saved path is
// valid independently of the menu (looseCombos), even before it opens.
var imageUploadSpec: [Any] { [[String](), ["image_upload": true]] }

// MARK: - Helpers

func modelInput(_ inputs: [String: Any], _ key: String) throws -> ModelRef {
    if case .flow(let m)? = inputs[key] as? Value {
        throw NodeError("\(m.model.displayName) currently supports text-to-image only in this node.")
    }
    guard case .model(let m)? = inputs[key] as? Value else { throw NodeError("Connect input \(key).") }
    return m
}

func flowInput(_ inputs: [String: Any], _ key: String) -> FlowRef? {
    if case .flow(let m)? = inputs[key] as? Value { return m }
    return nil
}

func flowClipInput(_ inputs: [String: Any], _ key: String) -> FlowTextEncoding? {
    switch inputs[key] as? Value {
    case .flowClip(let c)?: return c
    case .flow(let m)?: return m.model
    default: return nil
    }
}

/// A STRING input: widget value or a linked string output.
func stringInput(_ inputs: [String: Any], _ key: String) -> String? {
    if case .string(let s)? = inputs[key] as? Value { return s }
    return inputs[key] as? String
}

func loraSpec(_ env: Environment, _ name: String, _ strength: Double) throws -> LoRASpec? {
    if name.isEmpty || name == "None" || strength == 0 { return nil }
    guard let url = env.findModelFile(env.lorasDir, name), FileManager.default.fileExists(atPath: url.path) else {
        throw NodeError("LoRA not found: \(name)")
    }
    return LoRASpec(path: url.path, strength: Float(strength))
}

/// Applies a LoRA list to a model (and clip, when connected), like SDMLX's LoRA loaders.
func addLoRAs(_ specs: [LoRASpec], model: ModelRef, clip: ModelRef?) -> NodeResult {
    var m = model
    m.unetLoRAs += specs
    var c = clip
    c?.clipLoRAs += specs
    return NodeResult(outputs: [.model(m), c.map { .model($0) }])
}

// Append optional controls so existing workflow widget and connection positions stay stable.
private let upscaleMaskInputs: [(String, [Any])] = [
    ("denoise_mask", ["MASK", ["tooltip": "White uses denoise, black uses denoise_min. Grey starts sampling later. A disconnected mask or a mask with no value above 1/255 uses denoise across the whole image."]]),
    ("denoise_min", ["FLOAT", ["default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01,
        "tooltip": "Denoise in black areas. Set to 0 to preserve the resized image there. Limited to denoise."]]),
    ("mask_blur", ["INT", ["default": 16, "min": 0, "max": 128, "step": 1,
        "tooltip": "Feather the mask in output pixels before sampling. Set to 0 for sharp edges."]]),
    ("invert_mask", ["BOOLEAN", ["default": false, "tooltip": "Swap the black and white areas of the denoise mask."]]),
    ("detail_steps", ["INT", ["default": 0, "min": 0, "max": 32, "step": 1,
        "tooltip": "Extra steps at the end of masked sampling. Try 4–8 to refine low-denoise areas. All active areas share the extra steps. Empty or disconnected masks skip them."]]),
]

private func upscaleMask(_ inputs: [String: Any], width: Int, height: Int, batch: Int, factor: Int = 8) throws -> UpscaleDenoise? {
    guard let value = inputs["denoise_mask"] else { return nil }
    guard case .mask(let mask)? = value as? Value else { throw NodeError("Connect a MASK to denoise_mask.") }
    let denoise = asDouble(inputs["denoise"]) ?? 1
    let floor = asDouble(inputs["denoise_min"]) ?? 0.15
    if denoise > 0 && floor >= denoise { return nil }
    return try UpscaleDenoise(mask: mask, width: width, height: height, batch: batch, factor: factor,
                              minimumDenoise: floor, denoise: denoise, blur: min(128, max(0, asInt(inputs["mask_blur"]) ?? 16)),
                              invert: asBool(inputs["invert_mask"]) ?? false, detailSteps: asInt(inputs["detail_steps"]) ?? 0)
}

/// Reads the shared sampler widgets and applies LoRAs plus the chosen speed patch to the UNet.
func samplerOptions(_ inputs: [String: Any], model ref: ModelRef, patches: [String: URL]) throws -> SampleOptions {
    var o = SampleOptions()
    o.steps = asInt(inputs["steps"]) ?? 20
    o.cfg = Float(asDouble(inputs["cfg"]) ?? 7)
    if asBool(inputs["force_no_cfg"]) == true { o.cfg = 1 }
    o.seed = asUInt64(inputs["seed"]) ?? 0
    o.sampler = inputs["sampler_name"] as? String ?? "euler"
    o.scheduler = inputs["scheduler"] as? String ?? "simple"
    if o.scheduler == "moss" { throw NodeError("The moss scheduler requires a MOSS model.") }
    o.denoise = asDouble(inputs["denoise"]) ?? 1
    o.ipAdapters = ref.ipAdapters
    var unetSet = ref.unetLoRAs
    let patch = inputs["speed_patch"] as? String ?? "None"
    if patch != "None" {
        guard let url = patches[patch] else { throw NodeError("Speed patch not installed: \(patch)") }
        let strength = asDouble(inputs["patch_strength"]) ?? 1
        if strength != 0 { unetSet.append(LoRASpec(path: url.path, strength: Float(strength))) }
    }
    try ref.model.applyLoRAs(unet: unetSet, clip: nil)
    if let sp = inputs["spectrum_acceleration"] as? String, sp != "off", sp != "auto" {
        log("  Spectrum acceleration is unavailable in Swift. Using standard sampling.")
    }
    return o
}

func previewSender(_ inputs: [String: Any], _ ctx: NodeContext) -> ((MLXArray) -> Void)? {
    livePreview(inputs, ctx, space: "sdxl")
}

/// Round a scaled or custom size up to the requested pixel grid.
func hiresTarget(_ img: SDXLImages, factor: Double?, customW: Int, customH: Int, multiple: Int = 64) -> (Int, Int) {
    var w = customW, h = customH
    if let f = factor {
        w = Int((Double(img.width) * f).rounded())
        h = Int((Double(img.height) * f).rounded())
    }
    func up(_ v: Int) -> Int { max(multiple, (v + multiple - 1) / multiple * multiple) }
    return (up(w), up(h))
}

func makeNodes(env: Environment) -> [String: NodeDef] {
    var defs: [NodeDef] = []
    let loras = [""] + env.loras()
    let packages = env.sdxlPackages()
    let mossPackages = env.mossPackages()
    let qwenPackages = env.qwen21Packages()
    let flux2Packages = env.flux2Packages()
    let ltxPackages = env.ltxPackages()
    let containers = env.containers()
    let containerNames = containers.keys.sorted { $0.lowercased() < $1.lowercased() }
    let ltxFiles = env.ltxDiffusionModels()
    let flowFiles = env.flowDiffusionModels() + ltxFiles
    var families: [String: String] = [:]
    for p in packages { families["sdmlx/" + p] = "sdxl" }
    for p in mossPackages { families["sdmlx/" + p] = "moss-image" }
    for p in qwenPackages { families["sdmlx/" + p] = "qwen21" }
    for p in flux2Packages { families["sdmlx/" + p] = "flux2" }
    for p in ltxPackages { families["sdmlx/" + p] = "ltx2" }
    for (p, f) in containers { families["sdmlx/" + p] = f == "moss" ? "moss-image" : f }
    let checkpoints = env.sdxlCheckpoints()
    for file in checkpoints { families[file] = "sdxl" }
    for file in flowFiles {
        if let url = env.modelURL(env.diffusionModelsDir, file), let family = env.flowFamily(url) {
            families["diffusion_models/" + file] = family == "moss" ? "moss-image" : family
        }
    }
    func flowValues(_ key: String) throws -> [Value?] {
        let m = try env.loadFlow(key)
        return [.flow(FlowRef(model: m)), .flowClip(m), .flow(FlowRef(model: m))]
    }
    /// Resolves a loader selection to the loader's three outputs.
    func loadSelection(_ name: String) throws -> [Value?] {
        if name.hasPrefix("sdmlx/") {
            let pkg = String(name.dropFirst(6))
            if env.sdmlxPackageURL(pkg).flatMap(ModelContainer.init) != nil { return try env.loadContainer(pkg) }
            if mossPackages.contains(pkg) { return try flowValues("moss:" + pkg) }
            if qwenPackages.contains(pkg) { return try flowValues("qwen21:" + pkg) }
            if flux2Packages.contains(pkg) { return try flowValues("flux2:" + pkg) }
            if ltxPackages.contains(pkg) {
                let m = Value.ltxModel(try env.loadLTX(pkg), loras: [], face: nil)
                return [m, m, m]
            }
            let v = Value.model(ModelRef(model: try env.loadModel(pkg)))
            return [v, v, v]
        }
        if name.hasPrefix("diffusion_models/") {
            let file = String(name.dropFirst(17))
            // the chosen file itself comes first
            if ltxFiles.contains(file) {
                let m = Value.ltxModel(try env.loadLTX(name), loras: [], face: nil)
                return [m, m, m]
            }
            if let u = env.modelURL(env.diffusionModelsDir, file), env.flowFamily(u) != nil { return try flowValues("file:" + file) }
            // file gone, but the Suite imported it into a package named after (or holding) it
            let fileName = (file as NSString).lastPathComponent
            let stem = (fileName as NSString).deletingPathExtension
            for (prefix, list) in [("moss:", mossPackages), ("qwen21:", qwenPackages), ("flux2:", flux2Packages)] {
                if let pkg = list.first(where: { ($0 as NSString).lastPathComponent == stem + ".sdmlx" }) {
                    return try flowValues(prefix + pkg)
                }
            }
            if let pkg = mossPackages.first(where: { p in
                env.sdmlxPackageURL(p).map { FileManager.default.fileExists(atPath: $0.appending(path: "transformer/" + fileName).path) } ?? false
            }) { return try flowValues("moss:" + pkg) }
            throw NodeError("Model not found: \(name)")
        }
        let v = Value.model(ModelRef(model: try env.loadModel("checkpoint:" + name)))
        return [v, v, v]
    }
    let patches = env.speedPatches()

    // MARK: Loaders
    // The Suite's memory switch: kept (hidden, without effect) so workflows open unchanged here and there. ComfyUI-S
    // has one setting for all workflows instead (app: Settings > Speicher).
    let memorySwitch: (String, [Any]) = ("memory_assist", [["auto", "max_performance", "low_memory", "off"], ["default": "auto", "hidden": true]])
    defs.append(NodeDef(
        name: "SDMLX_Loader", displayName: "🍏 SDMLX Loader", category: "SDMLX/Loaders",
        pythonModule: "custom_nodes.sdmlx",
        required: [
            ("package_name", [packages.isEmpty && mossPackages.isEmpty && qwenPackages.isEmpty && flux2Packages.isEmpty && ltxPackages.isEmpty && containers.isEmpty ? ["<no .sdmlx packages found>"] : (packages + mossPackages + qwenPackages + flux2Packages + ltxPackages + containerNames)]),
            memorySwitch,
        ],
        outputs: ["sdmlx_model", "mlx_clip", "mlx_vae"], outputNames: ["sdmlx_model", "mlx_clip", "mlx_vae"],
        looseCombos: ["memory_assist"],
        run: { inputs, _ in
            NodeResult(outputs: try loadSelection("sdmlx/" + (inputs["package_name"] as? String ?? "")))
        }))
    defs.append(NodeDef(
        name: "SDMLX_CheckpointLoader", displayName: "🍏 SDMLX Loader Universal", category: "SDMLX/Loaders",
        pythonModule: "custom_nodes.sdmlx",
        required: [
            ("ckpt_name", [[""] + checkpoints + flowFiles.sorted { $0.lowercased() < $1.lowercased() }.map { "diffusion_models/" + $0 }
                           + (packages + mossPackages + qwenPackages + flux2Packages + ltxPackages + containerNames).sorted { $0.lowercased() < $1.lowercased() }.map { "sdmlx/" + $0 },
                           ["sdmlxPackageFamilies": families]]),
            memorySwitch,
        ],
        // The Suite's explicit contracts; Swift recognises the package itself, so all of them behave like auto
        optional: [("source_contract", [["auto", "LTX-2 Base/Dev", "LTX-2 Distilled", "LTX-2 Distilled 1.1", "LTX-2.5 Redgraft reference (Lab)",
                                         "Krea 2 Turbo", "Krea 2 Raw"], ["default": "auto", "hidden": true]])],
        outputs: ["sdmlx_model", "mlx_clip", "mlx_vae"], outputNames: ["sdmlx_model", "mlx_clip", "mlx_vae"],
        looseCombos: ["ckpt_name", "memory_assist"],
        run: { inputs, _ in
            let name = inputs["ckpt_name"] as? String ?? ""
            guard !name.isEmpty else { throw NodeError("Select a model.") }
            return NodeResult(outputs: try loadSelection(name))
        }))

    // The Suite's native Krea 2 / FLUX-family loader: a transformer file from diffusion_models (text encoder and
    // VAE come from SDMLX_CLIPLoader / SDMLX_VAELoader), like UNETLoader. Deprecated: the Universal Loader loads
    // Krea 2 with its text encoder and VAE; kept only so old workflows still run.
    let krea2Files = env.unetFiles().filter { $0.lowercased().contains("krea") }
    var kreaLoader = NodeDef(
        name: "SDMLXFluxNativeLoader", displayName: "🍏 SDMLX Krea 2 Loader (deprecated)", category: "SDMLX/Loaders",
        pythonModule: "custom_nodes.sdmlx",
        description: "Deprecated. Use SDMLX Loader Universal to load Krea 2 with its text encoder and VAE.",
        required: [
            ("model_name", [krea2Files.isEmpty ? ["<no Krea 2 models found>"] : krea2Files]),
            ("source_contract", [["auto", "Krea 2 Turbo", "Krea 2 Raw"], ["default": "auto"]]),
        ],
        outputs: ["sdmlx_model"], outputNames: ["sdmlx_model"],
        looseCombos: ["model_name"],
        run: { inputs, _ in
            let name = inputs["model_name"] as? String ?? ""
            guard !name.isEmpty, !name.hasPrefix("<") else { throw NodeError("Select a Krea 2 model.") }
            let m = try env.loadUNet(name)
            return NodeResult(outputs: [.flow(FlowRef(model: m))])
        })
    kreaLoader.deprecated = true
    defs.append(kreaLoader)

    // MARK: LoRA
    defs.append(NodeDef(
        name: "SDMLX_LoraLoader", displayName: "🍏 SDMLX LoRA Loader", category: "SDMLX/LoRA",
        pythonModule: "custom_nodes.sdmlx",
        required: [
            ("sdmlx_model", ["sdmlx_model"]),
            ("lora_name", [loras]),
            ("strength", ["FLOAT", ["default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05]]),
            ("enabled", ["BOOLEAN", ["default": true]]),
        ],
        optional: [("mlx_clip", ["mlx_clip"]), ("lora_scheduler", ["sdmlx_schedule"])],
        outputs: ["sdmlx_model", "mlx_clip"], outputNames: ["sdmlx_model", "mlx_clip"],
        looseCombos: ["lora_name"],
        run: { inputs, _ in
            func model() throws -> ModelRef { try modelInput(inputs, "sdmlx_model") }
            var clip: ModelRef?
            if case .model(let c)? = inputs["mlx_clip"] as? Value { clip = c }
            if let schedule = scheduleInput(inputs, "lora_scheduler") {
                // A scheduled adapter affects only the denoiser. Keep the connected CLIP unchanged.
                let name = stringInput(inputs, "lora_name") ?? ""
                guard asBool(inputs["enabled"]) != false, !name.isEmpty, name != "None" else {
                    return NodeResult(outputs: [inputs["sdmlx_model"] as? Value, inputs["mlx_clip"] as? Value])
                }
                if case .ltxModel? = inputs["sdmlx_model"] as? Value {
                    throw NodeError("LTX does not support the image LoRA scheduler. Disconnect lora_scheduler to use a fixed strength.")
                }
                if MossSpeedCache.alreadyMerged(inputs, name: name) {
                    throw NodeError("This LoRA is already merged. Select the original MOSS checkpoint to schedule its strength.")
                }
                guard let file = try loraSpec(env, name, 1) else { throw NodeError("Select a LoRA.") }
                let spec = LoRASpec(path: file.path, strength: 1, schedule: schedule)
                if var ref = flowInput(inputs, "sdmlx_model") {
                    // A truly constant curve may use the normal fixed-strength fast paths (including LoKr).
                    if schedule.start == 0, schedule.end == 1, schedule.minimum == schedule.maximum {
                        if schedule.minimum != 0 {
                            ref.loras.append(LoRASpec(path: file.path, strength: Float(schedule.minimum)))
                        }
                    } else {
                        ref.loras.append(spec)
                    }
                    return NodeResult(outputs: [.flow(ref), inputs["mlx_clip"] as? Value])
                }
                var r = try model()
                r.unetLoRAs.append(spec)
                return NodeResult(outputs: [.model(r), inputs["mlx_clip"] as? Value])
            }
            var specs: [LoRASpec] = []
            if asBool(inputs["enabled"]) != false,
               !MossSpeedCache.alreadyMerged(inputs, name: inputs["lora_name"] as? String),
               let s = try loraSpec(env, inputs["lora_name"] as? String ?? "", asDouble(inputs["strength"]) ?? 1) {
                specs.append(s)
            }
            if let r = flowLoRAResult(inputs, specs, clipKey: "mlx_clip") { return r }
            return addLoRAs(specs, model: try model(), clip: clip)
        }))

    var multi: [(String, [Any])] = [("sdmlx_model", ["sdmlx_model"]),
                                     ("slot_count", ["INT", ["default": 1, "min": 1, "max": multiLoRASlots, "socketless": true]])]
    for i in 1 ... multiLoRASlots {
        multi.append(("enabled_\(i)", ["BOOLEAN", ["default": true, "socketless": true]]))
        multi.append(("lora_\(i)", [loras, ["socketless": true]]))
        multi.append(("strength_\(i)", ["FLOAT", ["default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05, "socketless": true]]))
    }
    defs.append(NodeDef(
        name: "SDMLX_MultiLoraLoader", displayName: "🍏 SDMLX Multi LoRA Loader", category: "SDMLX/LoRA",
        pythonModule: "custom_nodes.sdmlx",
        required: multi, optional: [("mlx_clip", ["mlx_clip"])],
        outputs: ["sdmlx_model", "mlx_clip"], outputNames: ["sdmlx_model", "mlx_clip"],
        looseCombos: Set((1 ... multiLoRASlots).map { "lora_\($0)" }),
        run: { inputs, _ in
            var clip: ModelRef?
            if case .model(let c)? = inputs["mlx_clip"] as? Value { clip = c }
            let count = max(1, min(multiLoRASlots, asInt(inputs["slot_count"]) ?? 1))
            var specs: [LoRASpec] = []
            for i in 1 ... count where asBool(inputs["enabled_\(i)"]) != false {
                if MossSpeedCache.alreadyMerged(inputs, name: inputs["lora_\(i)"] as? String) { continue }
                if let s = try loraSpec(env, inputs["lora_\(i)"] as? String ?? "", asDouble(inputs["strength_\(i)"]) ?? 1) {
                    specs.append(s)
                }
            }
            if let r = flowLoRAResult(inputs, specs, clipKey: "mlx_clip") { return r }
            return addLoRAs(specs, model: try modelInput(inputs, "sdmlx_model"), clip: clip)
        }))

    // MARK: Conditioning
    defs.append(NodeDef(
        name: "SDMLX_CLIPTextEncode", displayName: "🍏 SDMLX CLIP Text Encode", category: "SDMLX/Conditioning",
        pythonModule: "custom_nodes.sdmlx",
        required: [("mlx_clip", ["mlx_clip"]), ("text", ["STRING", ["multiline": true, "default": ""]])],
        outputs: ["mlx_conditioning"], outputNames: ["mlx_conditioning"],
        run: { inputs, _ in
            if let te = flowClipInput(inputs, "mlx_clip") {
                return NodeResult(outputs: [try flowEncode(te, stringInput(inputs, "text") ?? "")])
            }
            if case .ltxClip(let gemma)? = inputs["mlx_clip"] as? Value { return NodeResult(outputs: [.ltxText(stringInput(inputs, "text") ?? "", gemma: gemma)]) }
            let clip = try modelInput(inputs, "mlx_clip")
            try clip.model.applyLoRAs(unet: nil, clip: clip.clipLoRAs)
            return NodeResult(outputs: [.conditioning(try clip.model.encode(inputs["text"] as? String ?? "", clipLayer: clip.clipLayer))])
        }))

    // MARK: Latents and images
    defs.append(NodeDef(
        name: "EmptyLatentImage", displayName: "Empty Latent Image", category: "latent",
        pythonModule: "nodes", description: "Create a new batch of empty latent images to be denoised via sampling.",
        required: [
            ("width", ["INT", ["default": 1024, "min": 16, "max": 16384, "step": 8]]),
            ("height", ["INT", ["default": 1024, "min": 16, "max": 16384, "step": 8]]),
            ("batch_size", ["INT", ["default": 1, "min": 1, "max": 4096]]),
        ],
        outputs: ["LATENT"], outputNames: ["LATENT"],
        run: { inputs, _ in
            let w = (asInt(inputs["width"]) ?? 1024) / 8 * 8, h = (asInt(inputs["height"]) ?? 1024) / 8 * 8
            let b = asInt(inputs["batch_size"]) ?? 1
            guard w >= 64, h >= 64 else { throw NodeError("Width and height must each be at least 64.") }
            guard b >= 1, b <= 64 else { throw NodeError("batch_size must be between 1 and 64.") }
            return NodeResult(outputs: [.latent(.empty(width: w, height: h, batch: b))])
        }))

    defs.append(NodeDef(
        name: "LoadImage", displayName: "Load Image", category: "image", pythonModule: "nodes",
        description: "Load an image from the input folder.",
        required: [("image", imageUploadSpec)],
        outputs: ["IMAGE", "MASK"], outputNames: ["IMAGE", "MASK"],
        looseCombos: ["image"],
        run: { inputs, _ in
            var name = inputs["image"] as? String ?? ""
            var root = env.inputDir
            // ComfyUI annotated names: "file.png [output]"
            for (tag, dir) in [(" [output]", env.outputDir), (" [input]", env.inputDir), (" [temp]", env.tempDir)]
            where name.hasSuffix(tag) {
                name = String(name.dropLast(tag.count))
                root = dir
            }
            guard !name.isEmpty else { throw NodeError("Select an image in the Load Image node.") }
            guard let url = safeChild(root, name), FileManager.default.fileExists(atPath: url.path) else {
                throw NodeError("Image not found: \(name)")
            }
            let (img, mask) = try SDXLImages.load(url: url)
            return NodeResult(outputs: [.images(img), .mask(mask)])
        }))

    defs.append(NodeDef(
        name: "SDMLX_VAEEncode", displayName: "🍏 SDMLX VAE Encode", category: "SDMLX/Latent",
        pythonModule: "custom_nodes.sdmlx",
        required: [("image", ["IMAGE"]), ("mlx_vae", ["mlx_vae"])],
        outputs: ["LATENT,mlx_latent"], outputNames: ["latent"],
        run: { inputs, _ in
            guard case .images(let img)? = inputs["image"] as? Value else { throw NodeError("Missing image") }
            if let (z, family) = try flowEncode(img, vae: inputs["mlx_vae"]) { return NodeResult(outputs: [.flowLatent(z, family: family)]) }
            let vae = try modelInput(inputs, "mlx_vae")
            return NodeResult(outputs: [.latent(vae.model.encodeImages(img))])
        }))

    // MARK: Sampler
    let flowPatches = env.flowSpeedPatches()
    let patchOptions = ["None"] + (Array(patches.keys) + Array(flowPatches.keys)).sorted { $0.lowercased() < $1.lowercased() }
    var patchFamilies: [String: String] = Dictionary(uniqueKeysWithValues: patches.keys.map { ($0, "sdxl") })
    for (k, v) in flowPatches { patchFamilies[k] = v.family }
    defs.append(NodeDef(
        name: "SDMLX_KSampler", displayName: "🍏 SDMLX KSampler", category: "SDMLX/Sampling",
        pythonModule: "custom_nodes.sdmlx",
        required: [
            ("sdmlx_model", ["sdmlx_model"]),
            ("mlx_vae", ["mlx_vae"]),
            ("positive", ["mlx_conditioning"]),
            ("negative", ["mlx_conditioning"]),
            ("latent_image", ["LATENT"]),
            ("seed", ["INT", ["default": 0, "min": 0, "max": seedMax]]),
            ("steps", ["INT", ["default": 25, "min": 1, "max": 100]]),
            ("cfg", ["FLOAT", ["default": 7.0]]),
            ("sampler_name", [SDXLSampling.samplers, ["default": "euler"]]),
            ("scheduler", [SDXLSampling.schedulers + ["moss", MiniMaxH3Model.nativeScheduler], ["default": "simple"]]),
            ("force_no_cfg", ["BOOLEAN", ["default": false]]),
            ("denoise", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01]]),
            ("speed_patch", [patchOptions, ["default": "None", "sdmlxPatchFamilies": patchFamilies,
                                            "comfyswiftPresets": env.speedPatchPresets()]]),
            ("patch_strength", ["FLOAT", ["default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05]]),
            ("spectrum_acceleration", [["off"], ["default": "off"]]),
            ("preview", ["BOOLEAN", ["default": false]]),
        ],
        optional: [
            ("speed_patch_input", ["sdmlx_speed_patch"]),
            ("spectrum_acceleration_advanced", ["sdmlx_spectrum_acceleration"]),
        ],
        hidden: [("unique_id", "UNIQUE_ID"), ("prompt", "PROMPT")],
        outputs: ["IMAGE", "mlx_latent"], outputNames: ["image", "latent"],
        run: { inputs, ctx in
            if let flow = flowInput(inputs, "sdmlx_model") { return try flowSample(flow, inputs, ctx) }
            if (inputs["scheduler"] as? String) == "moss" { throw NodeError("The moss scheduler requires a MOSS model.") }
            let ref = try modelInput(inputs, "sdmlx_model")
            let vae = try modelInput(inputs, "mlx_vae")
            guard case .conditioning(let pos)? = inputs["positive"] as? Value,
                  case .conditioning(let neg)? = inputs["negative"] as? Value,
                  case .latent(let latent)? = inputs["latent_image"] as? Value
            else { throw NodeError("Connect all required KSampler inputs.") }
            if inputs["speed_patch_input"] != nil || inputs["spectrum_acceleration_advanced"] != nil {
                throw NodeError("Speed patch and Spectrum inputs are unsupported in Swift.")
            }

            var o = SampleOptions()
            o.steps = asInt(inputs["steps"]) ?? 25
            o.cfg = Float(asDouble(inputs["cfg"]) ?? 7)
            if asBool(inputs["force_no_cfg"]) == true { o.cfg = 1 }
            o.seed = asUInt64(inputs["seed"]) ?? 0
            o.sampler = inputs["sampler_name"] as? String ?? "euler"
            o.scheduler = inputs["scheduler"] as? String ?? "simple"
            o.denoise = asDouble(inputs["denoise"]) ?? 1
            o.differential = ref.differential
            o.ipAdapters = ref.ipAdapters

            var unetSet = ref.unetLoRAs
            let patch = inputs["speed_patch"] as? String ?? "None"
            if patch != "None" {
                guard let url = patches[patch] else { throw NodeError("Speed patch not installed: \(patch)") }
                let strength = asDouble(inputs["patch_strength"]) ?? 1
                if strength != 0 { unetSet.append(LoRASpec(path: url.path, strength: Float(strength))) }
            }
            try ref.model.applyLoRAs(unet: unetSet, clip: nil)

            let t0 = Date()
            let out = try ref.model.sample(
                positive: pos, negative: neg, latent: latent, options: o, progress: ctx.progress,
                preview: livePreview(inputs, ctx, space: "sdxl"))
            let secs = Date().timeIntervalSince(t0)
            let evals = SamplerCatalog.callsPerStep(o.sampler) * o.steps
            log(String(format: "  Sampling %@/%@ %d steps: %.2f s (%.2f it/s), peak %@", o.sampler, o.scheduler, o.steps, secs,
                       Double(evals) / secs, gbString(peakMonitor.take())))
            // The image output is only decoded when something uses it.
            var images: Value?
            if ctx.usedOutputs.contains(0) {
                let td = Date()
                images = .images(vae.model.decode(out))
                log(String(format: "  VAE-Decode: %.2f s, peak %@", Date().timeIntervalSince(td), gbString(peakMonitor.take())))
            }
            return NodeResult(outputs: [images, .latent(out)])
        }))

    defs.append(NodeDef(
        name: "SDMLX_DifferentialDiffusion", displayName: "🍏 SDMLX Differential Diffusion", category: "SDMLX/Inpaint",
        pythonModule: "custom_nodes.sdmlx",
        required: [
            ("mlx_model", ["sdmlx_model"]),
            ("strength", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05]]),
            ("enabled", ["BOOLEAN", ["default": true]]),
        ],
        outputs: ["sdmlx_model"], outputNames: ["sdmlx_model"],
        run: { inputs, _ in
            NodeResult(outputs: [try differentialDiffusion(inputs["mlx_model"] as? Value, strength: asDouble(inputs["strength"]) ?? 1,
                                                           enabled: asBool(inputs["enabled"]) ?? true)])
        }))

    defs.append(NodeDef(
        name: "SDMLX_KSamplerAdvanced", displayName: "🍏 SDMLX KSampler Advanced", category: "SDMLX/Sampling",
        pythonModule: "custom_nodes.sdmlx",
        required: [
            ("sdmlx_model", ["sdmlx_model"]),
            ("mlx_vae", ["mlx_vae"]),
            ("positive", ["mlx_conditioning"]),
            ("negative", ["mlx_conditioning"]),
            ("latent_image", ["LATENT,mlx_latent"]),
            ("add_noise", ["BOOLEAN", ["default": true]]),
            ("noise_seed", ["INT", ["default": 0, "min": 0, "max": seedMax]]),
            ("steps", ["INT", ["default": 25, "min": 1, "max": 10000]]),
            ("cfg", ["FLOAT", ["default": 7.0]]),
            ("sampler_name", [SDXLSampling.samplers, ["default": "euler"]]),
            ("scheduler", [SDXLSampling.schedulers + [MiniMaxH3Model.nativeScheduler], ["default": "simple"]]),
            ("force_no_cfg", ["BOOLEAN", ["default": false]]),
            ("start_at_step", ["INT", ["default": 0, "min": 0, "max": 10000]]),
            ("end_at_step", ["INT", ["default": 10000, "min": 0, "max": 10000]]),
            ("speed_patch", [patchOptions, ["default": "None", "sdmlxPatchFamilies": patchFamilies,
                                            "comfyswiftPresets": env.speedPatchPresets()]]),
            ("patch_strength", ["FLOAT", ["default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05]]),
            ("spectrum_acceleration", [["off"], ["default": "off"]]),
            ("return_with_leftover_noise", [["disable", "enable"], ["default": "disable"]]),
            ("preview", ["BOOLEAN", ["default": false]]),
        ],
        optional: [
            ("speed_patch_input", ["sdmlx_speed_patch"]),
            ("spectrum_acceleration_advanced", ["sdmlx_spectrum_acceleration"]),
        ],
        hidden: [("unique_id", "UNIQUE_ID"), ("prompt", "PROMPT")],
        outputs: ["IMAGE", "mlx_latent"], outputNames: ["image", "latent"],
        run: { inputs, ctx in
            if inputs["speed_patch_input"] != nil || inputs["spectrum_acceleration_advanced"] != nil {
                throw NodeError("Speed patch and Spectrum inputs are unsupported in Swift.")
            }
            if flowInput(inputs, "sdmlx_model") == nil, let patch = inputs["speed_patch"] as? String, patch != "None" {
                guard let url = patches[patch] else { throw NodeError("Speed patch not installed: \(patch)") }
                let ref = try modelInput(inputs, "sdmlx_model")
                let strength = asDouble(inputs["patch_strength"]) ?? 1
                var sub = inputs
                if strength != 0 {
                    var r = ref
                    r.unetLoRAs.append(LoRASpec(path: url.path, strength: Float(strength)))
                    sub["sdmlx_model"] = Value.model(r)
                }
                return try ksamplerAdvanced(sub, ctx, modelKey: "sdmlx_model")
            }
            return try ksamplerAdvanced(inputs, ctx, modelKey: "sdmlx_model")
        }))

    defs.append(NodeDef(
        name: "SDMLX_VAEDecode", displayName: "🍏 SDMLX VAE Decode", category: "SDMLX/Latent",
        pythonModule: "custom_nodes.sdmlx",
        required: [("mlx_latent", ["mlx_latent,LATENT"]), ("mlx_vae", ["mlx_vae"])],
        outputs: ["IMAGE"], outputNames: ["IMAGE"],
        run: { inputs, _ in
            if case .flowLatent? = inputs["mlx_latent"] as? Value {
                return NodeResult(outputs: [.images(try flowDecode(inputs["mlx_latent"], vae: inputs["mlx_vae"]))])
            }
            guard case .latent(let l)? = inputs["mlx_latent"] as? Value else { throw NodeError("Missing mlx_latent") }
            let vae = try modelInput(inputs, "mlx_vae")
            return NodeResult(outputs: [.images(vae.model.decode(l))])
        }))


    // MARK: Inpaint, Hires Fix, Tiled Upscale
    defs.append(NodeDef(
        name: "SDMLX_InpaintConditioning", displayName: "🍏 SDMLX Inpaint Conditioning", category: "SDMLX/Inpaint",
        pythonModule: "custom_nodes.sdmlx",
        required: [("positive", ["mlx_conditioning"]), ("negative", ["mlx_conditioning"]), ("pixels", ["IMAGE"]),
                   ("mlx_vae", ["mlx_vae"]), ("mask", ["MASK"]), ("noise_mask", ["BOOLEAN", ["default": true]])],
        hidden: [("unique_id", "UNIQUE_ID"), ("prompt", "PROMPT")],
        outputs: ["mlx_conditioning", "mlx_conditioning", "LATENT"], outputNames: ["positive", "negative", "latent"],
        run: { inputs, _ in
            guard case .images(let img)? = inputs["pixels"] as? Value, case .mask(let mask)? = inputs["mask"] as? Value,
                  let pos = inputs["positive"] as? Value, let neg = inputs["negative"] as? Value
            else { throw NodeError("Connect all required Inpaint Conditioning inputs.") }
            let vae = try modelInput(inputs, "mlx_vae")
            let latent = vae.model.inpaintLatent(image: img, mask: mask, noiseMask: asBool(inputs["noise_mask"]) != false)
            return NodeResult(outputs: [pos, neg, .latent(latent)])
        }))

    let sharedSampler: [(String, [Any])] = [
        ("seed", ["INT", ["default": 0, "min": 0, "max": seedMax]]),
        ("steps", ["INT", ["default": 20, "min": 1, "max": 100]]),
        ("cfg", ["FLOAT", ["default": 7.0]]),
        ("sampler_name", [SDXLSampling.samplers, ["default": "euler"]]),
        ("scheduler", [SDXLSampling.schedulers + ["moss"], ["default": "simple"]]),
        ("force_no_cfg", ["BOOLEAN", ["default": false]]),
        // same grouped menu as the KSampler (patches of the connected model family first, the others in submenus)
        ("speed_patch", [patchOptions, ["default": "None", "sdmlxPatchFamilies": patchFamilies,
                                        "comfyswiftPresets": env.speedPatchPresets()]]),
        ("patch_strength", ["FLOAT", ["default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05]]),
    ]
    func value(_ name: String) -> [Any] { sharedSampler.first { $0.0 == name }!.1 }

    defs.append(NodeDef(
        name: "SDMLX_InpaintDetailer", displayName: "🍏 SDMLX Inpaint Detailer", category: "SDMLX/Inpaint",
        pythonModule: "custom_nodes.sdmlx",
        required: [
            ("mlx_model", ["sdmlx_model"]), ("mlx_vae", ["mlx_vae"]), ("positive", ["mlx_conditioning"]),
            ("negative", ["mlx_conditioning"]), ("image", ["IMAGE"]), ("mask", ["MASK"]),
            // Widget order (layout 3, web/detailer_layout.js converts older workflows): size, mask, then sampling
            ("crop", ["FLOAT", ["default": 2.0, "min": 1.0, "max": 10.0, "step": 0.1]]),
            ("megapixels", ["FLOAT", ["default": 0.0, "min": 0.0, "max": 4.0, "step": 0.1,
                                      "tooltip": "> 0: the crop is rendered at this many megapixels (any shape) instead of guide_size / max_size. 0 = guide_size / max_size."]]),
            ("guide_size", ["FLOAT", ["default": 512.0, "min": 64.0, "max": 4096.0, "step": 8.0]]),
            ("guide_size_for", ["BOOLEAN", ["default": true, "label_on": "mask bbox", "label_off": "crop region"]]),
            ("max_size", ["FLOAT", ["default": 1024.0, "min": 64.0, "max": 4096.0, "step": 8.0]]),
            ("max_megapixels", ["FLOAT", ["default": 4.5, "min": 1.0, "max": 16.0, "step": 0.5]]),
            ("resize_method", [["lanczos", "bicubic", "bilinear"], ["default": "lanczos"]]),
            ("grow_mask", ["INT", ["default": 8, "min": 0, "max": 128, "step": 1,
                                   "tooltip": "Grows the mask by this many pixels before soft_mask, so the painted area stays fully new (MOSS patch: grow 8)."]]),
            ("soft_mask", ["INT", ["default": 0, "min": 0, "max": 64, "step": 1,
                                   "tooltip": "Blur of the grown mask, the same unit as the MOSS patch's mask_blur (16 = MOSS default). 0 = hard edge."]]),
            ("edge_shift", ["FLOAT", ["default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                      "tooltip": "Moves the soft edge outwards. 0 = centred on the grown mask edge (like the MOSS patch), 1 = completely outside: inside the grown mask nothing of the original shows through."]]),
            ("soft_mask_strength", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "With a soft mask, 1 uses Differential Diffusion. Darker areas start later. 0 uses the same soft mask at every step."]]),
            ("crop_blend", ["INT", ["default": 0, "min": 0, "max": 256, "step": 1,
                                  "tooltip": "Fade into the original only outside the edited area, in image pixels. 0 keeps the entire edit with no extra blending. Limited by the available crop margin."]]),
            ("denoise", ["FLOAT", ["default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01]]),
            ("seed", value("seed")), ("steps", ["INT", ["default": 12, "min": 1, "max": 100]]), ("cfg", value("cfg")),
            ("sampler_name", value("sampler_name")), ("scheduler", value("scheduler")), ("force_no_cfg", value("force_no_cfg")),
            ("speed_patch", value("speed_patch")), ("patch_strength", value("patch_strength")),
            ("spectrum_acceleration", [["off", "fast", "standard"], ["default": "off"]]),
            ("preview", ["BOOLEAN", ["default": false]]),
        ],
        optional: [("speed_patch_input", ["sdmlx_speed_patch"]), ("spectrum_acceleration_advanced", ["sdmlx_spectrum_acceleration"]),
                   // One input for all model families. The name stays qwen_setup, so saved workflows and the Suite keep working.
                   ("qwen_setup", ["sdmlx_qwen21_inpaint,sdmlx_moss_inpaint", ["display_name": "model_inpaint_patch"]])],
        hidden: [("unique_id", "UNIQUE_ID"), ("prompt", "PROMPT")],
        outputs: ["IMAGE"], outputNames: ["image"],
        // API prompts of the Suite (and of older Swift versions) do not have these yet
        defaultedInputs: ["megapixels", "grow_mask", "edge_shift"],
        run: { inputs, ctx in
            if inputs["speed_patch_input"] != nil || inputs["spectrum_acceleration_advanced"] != nil {
                throw NodeError("Speed patch and Spectrum inputs are unsupported in Swift.")
            }
            var d = DetailerSettings()
            d.crop = asDouble(inputs["crop"]) ?? 2
            d.guideSize = asDouble(inputs["guide_size"]) ?? 512
            d.guideForBBox = asBool(inputs["guide_size_for"]) != false
            d.maxSize = asDouble(inputs["max_size"]) ?? 1024
            d.softMask = asInt(inputs["soft_mask"]) ?? 0
            d.growMask = max(0, asInt(inputs["grow_mask"]) ?? 8)
            d.edgeShift = asDouble(inputs["edge_shift"]) ?? 0
            d.cropBlend = asInt(inputs["crop_blend"]) ?? 0
            d.maxMegapixels = asDouble(inputs["max_megapixels"]) ?? 4.5
            d.megapixels = max(0, asDouble(inputs["megapixels"]) ?? 0)
            if let flow = flowInput(inputs, "mlx_model") { return try flowInpaintDetail(flow, inputs, d, ctx) }
            let ref = try modelInput(inputs, "mlx_model")
            guard case .conditioning(let pos)? = inputs["positive"] as? Value, case .conditioning(let neg)? = inputs["negative"] as? Value,
                  case .images(let img)? = inputs["image"] as? Value, case .mask(let mask)? = inputs["mask"] as? Value
            else { throw NodeError("Connect all required Inpaint Detailer inputs.") }
            if inputs["qwen_setup"] != nil { throw NodeError("model_inpaint_patch supports MOSS and Qwen Image 2.1 only. Disconnect it for SDXL.") }
            var o = try samplerOptions(inputs, model: ref, patches: patches)
            // like the Suite: a soft mask switches on Differential Diffusion with soft_mask_strength
            if d.softMask > 0 { o.differential = max(0, min(1, asDouble(inputs["soft_mask_strength"]) ?? 1)) }
            let out = try ref.model.inpaintDetail(image: img, mask: mask, settings: d, positive: pos, negative: neg, options: o,
                                                  progress: ctx.progress, preview: previewSender(inputs, ctx),
                                                  placed: { c, ww, wh, left, top in
                                                      ctx.previewPlacement.value = PreviewPlacement(
                                                          crop: c, base: img, workWidth: ww, workHeight: wh, renderX: left, renderY: top,
                                                          renderWidth: c.renderWidth, renderHeight: c.renderHeight)
                                                  })
            return NodeResult(outputs: [.images(out)])
        }))

    func advancedValue(_ name: String) -> [Any] {
        var spec = value(name)
        var options = spec[1] as? JSON ?? [:]
        options["advanced"] = true
        spec[1] = options
        return spec
    }
    let hires = NodeDef(
        name: "SDMLX_HiresFix", displayName: "🍏 SDMLX Hires Fix", category: "SDMLX/Upscale",
        pythonModule: "custom_nodes.sdmlx",
        description: "Upscale and refine the whole image with SDXL, MOSS Image or Krea 2 (16-pixel grid, up to 4.5 MP). Use the upscaling model’s VAE and text conditioning.",
        required: [
            ("mlx_model", ["sdmlx_model"]), ("mlx_vae", ["mlx_vae"]), ("positive", ["mlx_conditioning"]),
            ("negative", ["mlx_conditioning"]), ("image", ["IMAGE"]),
            ("scale_factor", ["FLOAT", ["default": 1.5, "min": 1.0, "max": 2.0, "step": 0.05,
                "tooltip": "Multiplies both width and height. At 1.5× the target has about 2.25 times as many pixels."]]),
            ("custom_size", ["BOOLEAN", ["default": false, "advanced": true]]),
            ("custom_width", ["INT", ["default": 1536, "min": 64, "max": 4096, "step": 16]]),
            ("custom_height", ["INT", ["default": 1536, "min": 64, "max": 4096, "step": 16]]),
            ("resize_method", [["lanczos", "bicubic", "bilinear"], ["default": "lanczos", "advanced": true]]),
            ("denoise", ["FLOAT", ["default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01]]),
            ("seed", value("seed")), ("steps", value("steps")), ("cfg", value("cfg")),
            ("sampler_name", value("sampler_name")), ("scheduler", value("scheduler")), ("force_no_cfg", advancedValue("force_no_cfg")),
            ("speed_patch", advancedValue("speed_patch")), ("patch_strength", value("patch_strength")),
            ("decode_mode", [["auto", "full", "tiled"], ["default": "auto", "advanced": true, "tooltip": "Auto tiles the VAE decode from 2.5 MP. Sampling always runs on the whole image."]]),
            ("decode_tile_size", ["INT", ["default": 1024, "min": 512, "max": 2048, "step": 64]]),
            ("decode_overlap", ["INT", ["default": 128, "min": 0, "max": 512, "step": 64]]),
            ("preview", ["BOOLEAN", ["default": false]]),
        ],
        outputs: ["IMAGE", "mlx_latent"], outputNames: ["image", "latent"],
        run: { inputs, ctx in try runHiresFix(inputs, ctx, patches: patches) })
    defs.append(hires)

    defs.append(NodeDef(
        name: "SDMLX_TiledUpscale", displayName: "🍏 SDMLX Tiled Upscale", category: "SDMLX/Upscale",
        pythonModule: "custom_nodes.sdmlx",
        description: "Upscale in overlapping tiles with SDXL or Krea 2. The optional Tile ControlNet input is for SDXL only.",
        required: [
            ("mlx_model", ["sdmlx_model"]), ("mlx_vae", ["mlx_vae"]), ("positive", ["mlx_conditioning"]),
            ("negative", ["mlx_conditioning"]), ("image", ["IMAGE"]),
            ("scale", [["1.5x", "2x", "3x", "4x", "custom"], ["default": "2x"]]),
            ("custom_width", ["INT", ["default": 3072, "min": 64, "max": 8192, "step": 64]]),
            ("custom_height", ["INT", ["default": 3072, "min": 64, "max": 8192, "step": 64]]),
            ("resize_method", [["lanczos", "bicubic", "bilinear"], ["default": "lanczos"]]),
            ("tile_size", ["INT", ["default": 1024, "min": 512, "max": 1536, "step": 64]]),
            ("tile_overlap", ["INT", ["default": 128, "min": 0, "max": 512, "step": 64]]),
            ("tile_control_strength", ["FLOAT", ["default": 0.45, "min": 0.0, "max": 2.0, "step": 0.01]]),
            ("denoise", ["FLOAT", ["default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01]]),
            ("seed", value("seed")), ("steps", ["INT", ["default": 8, "min": 1, "max": 100]]), ("cfg", value("cfg")),
            ("sampler_name", value("sampler_name")), ("scheduler", value("scheduler")), ("force_no_cfg", value("force_no_cfg")),
            ("speed_patch", value("speed_patch")), ("patch_strength", value("patch_strength")),
            ("max_megapixels", ["FLOAT", ["default": 24.0, "min": 1.0, "max": 32.0, "step": 0.5]]),
            ("preview", ["BOOLEAN", ["default": false]]),
        ],
        optional: [("mlx_controlnet", ["mlx_controlnet"]), ("speed_patch_input", ["sdmlx_speed_patch"])],
        outputs: ["IMAGE"], outputNames: ["image"],
        run: { inputs, ctx in
            guard case .images(let img)? = inputs["image"] as? Value else { throw NodeError("Connect an image to Tiled Upscale.") }
            let scale = inputs["scale"] as? String ?? "2x"
            let (w, h) = hiresTarget(img, factor: scale == "custom" ? nil : Double(scale.dropLast()),
                                     customW: asInt(inputs["custom_width"]) ?? 3072, customH: asInt(inputs["custom_height"]) ?? 3072)
            let limit = Int(min(32_000_000, max(1, asDouble(inputs["max_megapixels"]) ?? 24) * 1_000_000))
            guard w * h <= limit else { throw NodeError("Tiled Upscale: target size \(w)×\(h) exceeds max_megapixels.") }
            if let flow = flowInput(inputs, "mlx_model"), flow.model.family == "krea2" {
                return try kreaTiledUpscale(flow, inputs, ctx, image: img, width: w, height: h)
            }
            let ref = try modelInput(inputs, "mlx_model")
            guard case .conditioning(let pos)? = inputs["positive"] as? Value, case .conditioning(let neg)? = inputs["negative"] as? Value
            else { throw NodeError("Connect all required Tiled Upscale inputs.") }
            var tileControl: (net: SDXLControlNet, strength: Double)?
            if inputs["mlx_controlnet"] != nil {
                guard case .controlNet(let net, _)? = inputs["mlx_controlnet"] as? Value else { throw NodeError("Connect an SDXL ControlNet to mlx_controlnet.") }
                if net.isUnion && net.typeCount < 7 { throw NodeError("Tiled Upscale requires Union ProMax or a Tile ControlNet.") }
                tileControl = (net, asDouble(inputs["tile_control_strength"]) ?? 0.45)
            }
            var o = try samplerOptions(inputs, model: ref, patches: patches)
            o.upscaleMask = try upscaleMask(inputs, width: w, height: h, batch: img.count)
            log("  Tiled Upscale \(img.width)×\(img.height) → \(w)×\(h)")
            let out = try ref.model.tiledUpscale(
                image: img, width: w, height: h, tileSize: asInt(inputs["tile_size"]) ?? 1024, overlap: asInt(inputs["tile_overlap"]) ?? 128,
                positive: pos, negative: neg, options: o, tileControl: tileControl, progress: ctx.progress, preview: previewSender(inputs, ctx))
            return NodeResult(outputs: [.images(out)])
        }))

    // MARK: Qwen Image 2.1, text encoders, small helpers
    // The Suite's "(auto-download)" entries still work when a workflow brings them (the local files are used), but the menu
    // does not offer them: this node downloads nothing.
    defs.append(llmLoader(env))
    let qwen21PEAuto = ["Qwen Image 2.1 / Prompt Enhancer T2I (auto-download)", "Qwen Image 2.1 / Prompt Enhancer I2I (auto-download)"]
    // Gemma 3 packages for LTX-2.3 below <SDMLX>/text_encoders, named like the Suite ("sdmlx/text_encoders/….sdmlx")
    let gemmaPackages = env.gemmaPackages().map { "sdmlx/" + $0 }
    let qwenFolders = env.qwen35Models()
    let teFiles = env.textEncoderFiles(folders: qwenFolders) + gemmaPackages
        + ltxPackages.filter { env.sdmlxPackageURL($0).map(Gemma4Text.isPackage) ?? false }.map { "sdmlx/\($0) [Gemma4 LTX-2.5 Lab]" }
    defs.append(NodeDef(
        name: "SDMLX_CLIPLoader", displayName: "🍏 SDMLX CLIP Loader", category: "SDMLX/Loaders",
        pythonModule: "custom_nodes.sdmlx",
        required: [
            ("text_encoder_name", [["Qwen Image 2.1 / Qwen3-VL 8B (local)"] + teFiles]),
            ("type", [["qwen_image", "flux2", "flux3", "ltx2", "qwen21", "qwen21_pe_t2i", "qwen21_pe_i2i", "krea2", "moss_image", "z_image"]]),
        ],
        outputs: ["mlx_clip"], outputNames: ["mlx_clip"],
        looseCombos: ["text_encoder_name"],
        run: { inputs, _ in
            let type = inputs["type"] as? String ?? "qwen21"
            if type == "ltx2" { return NodeResult(outputs: [.ltxClip(try env.gemmaDir(inputs["text_encoder_name"] as? String ?? ""))]) }
            if type.hasPrefix("qwen21_pe") {
                // Prompt enhancer: local Qwen3.5 / Qwen3.8 model folder from text_encoders (the official PE downloads are not supported)
                var name = inputs["text_encoder_name"] as? String ?? ""
                // The Suite's official PE downloads are not available here: use a local Qwen3.5 PE model instead
                if qwen21PEAuto.contains(name), let local = env.qwen35Models().keys.sorted().first(where: { $0.hasPrefix("Qwen3.5") }) {
                    log("  Prompt enhancer: \(name) is unavailable in Swift. Using local model \(local).")
                    name = local
                }
                guard let m = env.qwen35Models()[name] else {
                    throw NodeError("Prompt enhancer: select a local Qwen 3.5, 3.8 or 4 model from text_encoders. Automatic downloads are unavailable in Swift.")
                }
                return NodeResult(outputs: [.flowClip(try env.loadPromptEnhancer(m.url, key: name))])
            }
            return NodeResult(outputs: [.flowClip(try env.loadTextEncoder(inputs["text_encoder_name"] as? String ?? "", type: type))])
        }))
    var qwen21Text = NodeDef(
        name: "SDMLXQwen21Conditioning", displayName: "🍏 SDMLX Text Encode Qwen Image 2.1", category: "SDMLX/Conditioning",
        pythonModule: "custom_nodes.sdmlx",
        required: [
            ("clip", ["mlx_clip"]),
            ("prompt", ["STRING", ["multiline": true, "dynamicPrompts": true]]),
            ("negative_prompt", ["STRING", ["multiline": true, "dynamicPrompts": true]]),
            ("resolution", ["INT", ["default": 1024, "min": 0, "max": 4096, "step": 32]]),
        ],
        optional: [("vae", ["mlx_vae"])],
        outputs: ["mlx_conditioning", "mlx_conditioning", "LATENT"], outputNames: ["positive", "negative", "latent"],
        run: { inputs, ctx in
            guard let te = flowClipInput(inputs, "clip"), te.family == "qwen21" else {
                throw NodeError("Connect the Qwen Image 2.1 text encoder to clip (SDMLX CLIP Loader type qwen21).")
            }
            if let edit = try qwen21EditConditioning(te, inputs, ctx) { return edit }
            let pos = try flowEncode(te, stringInput(inputs, "prompt") ?? "")
            // The negative is only needed for CFG; ComfyUI encodes it anyway, so do the same when it is used.
            let neg: Value = ctx.usedOutputs.contains(1) ? try flowEncode(te, stringInput(inputs, "negative_prompt") ?? "") : pos
            let r = max(256, asInt(inputs["resolution"]) ?? 1024)
            return NodeResult(outputs: [pos, neg, .latent(.empty(width: r / 16 * 16, height: r / 16 * 16, batch: 1))])
        })
    // the growing list of reference images, like the Suite (required, but may stay empty)
    var qwen21Info = qwen21Text.info
    if var input = qwen21Info["input"] as? JSON, var req = input["required"] as? JSON, var order = qwen21Info["input_order"] as? JSON {
        let template: JSON = ["input": ["required": ["image": ["IMAGE", JSON()] as [Any]] as JSON] as JSON,
                              "names": (1 ... 16).map { "image_\($0)" }, "min": 0]
        req["images"] = ["COMFY_AUTOGROW_V3", ["template": template] as JSON] as [Any]
        input["required"] = req
        order["required"] = qwen21Text.required.map(\.0) + ["images"]
        qwen21Info["input"] = input
        qwen21Info["input_order"] = order
        qwen21Text.infoOverride = qwen21Info
    }
    defs.append(qwen21Text)
    defs.append(NodeDef(
        name: "PrimitiveStringMultiline", displayName: "String (Multiline)", category: "utils/primitive",
        pythonModule: "comfy_extras.nodes_primitive",
        required: [("value", ["STRING", ["multiline": true]])],
        outputs: ["STRING"], outputNames: ["STRING"],
        run: { inputs, _ in NodeResult(outputs: [.string(stringInput(inputs, "value") ?? "")]) }))
    defs.append(NodeDef(
        name: "PrimitiveString", displayName: "String", category: "utils/primitive",
        pythonModule: "comfy_extras.nodes_primitive",
        required: [("value", ["STRING", [String: Any]()])],
        outputs: ["STRING"], outputNames: ["STRING"],
        run: { inputs, _ in NodeResult(outputs: [.string(stringInput(inputs, "value") ?? "")]) }))
    defs.append(NodeDef(
        name: "ComfySwitchNode", displayName: "Switch", category: "logic",
        pythonModule: "comfy_extras.nodes_logic",
        required: [("switch", ["BOOLEAN", ["default": false]]),
                   ("on_false", ["*", ["lazy": true]]), ("on_true", ["*", ["lazy": true]])],
        outputs: ["*"], outputNames: ["output"],
        lazyOn: (input: "switch", skip: { v in asBool(v) == true ? ["on_false"] : ["on_true"] }),
        run: { inputs, _ in
            let key = asBool(inputs["switch"]) == true ? "on_true" : "on_false"
            guard let v = inputs[key] else { throw NodeError("Switch: connect input \(key).") }
            return NodeResult(outputs: [v as? Value ?? .string("\(v)")])
        }))
    defs.append(NodeDef(
        name: "PreviewAny", displayName: "Preview Any", category: "utils",
        pythonModule: "comfy_extras.nodes_preview_any",
        required: [("source", ["*", [String: Any]()])],
        outputs: [], outputNames: [], outputNode: true,
        run: { inputs, _ in
            var text = ""
            switch inputs["source"] {
            case let v as Value: if case .string(let s) = v { text = s } else { text = "\(v)" }
            case let s as String: text = s
            case let other?: text = "\(other)"
            case nil: break
            }
            return NodeResult(outputs: [], ui: ["text": [text]])
        }))

    // MARK: Output
    defs.append(NodeDef(
        name: "SaveImage", displayName: "Save Image", category: "image", pythonModule: "nodes",
        description: "Saves the input images to your ComfyUI output directory.",
        required: [
            ("images", ["IMAGE", ["tooltip": "The images to save."]]),
            ("filename_prefix", ["STRING", ["default": "ComfyUI", "tooltip": "The prefix for the file to save."]]),
        ],
        hidden: [("prompt", "PROMPT"), ("extra_pnginfo", "EXTRA_PNGINFO")],
        outputs: [], outputNames: [], outputNode: true,
        run: { inputs, ctx in
            guard case .images(let imgs)? = inputs["images"] as? Value else { throw NodeError("Missing images") }
            let saved = try env.save(imgs, prefix: inputs["filename_prefix"] as? String ?? "ComfyUI", kind: "output", ctx: ctx)
            return NodeResult(outputs: [], ui: ["images": saved])
        }))
    defs.append(NodeDef(
        name: sdmlxSaveImageClass, displayName: "🍏 SDMLX Save Image", category: "SDMLX/Image", pythonModule: "custom_nodes.sdmlx",
        description: "Saves the images like Save Image. With preview on, it shows the live preview of the samplers in front of it "
            + "while they work (also through VAE Decode, upscalers or a detailer), then the saved image.",
        required: [
            ("images", ["IMAGE", ["tooltip": "The images to save."]]),
            ("filename_prefix", ["STRING", ["default": "ComfyUI", "tooltip": "The prefix for the file to save."]]),
            ("preview", [LatentPreview.modes, ["default": "full_image",
                "tooltip": "Show live previews from upstream samplers. Use full_image to see the whole image, including the area the Inpaint Detailer is processing. Use crop to zoom in on that area. Select off to disable previews."]]),
            ("preview_method", [LatentPreview.methods, ["default": "auto",
                "tooltip": "TAESD shows a detailed full-size preview at each step. Built in for SDXL, Z-Image, MOSS/FLUX.2, Qwen 2.1 and Krea 2. Files in models/vae_approx take priority. Other models use latent2rgb. At 1024², SDXL takes about 45 ms per preview. Auto skips previews to keep overhead near 10% or less. Latent2rgb shows a rough color preview with minimal overhead."]]),
        ],
        hidden: [("prompt", "PROMPT"), ("extra_pnginfo", "EXTRA_PNGINFO")],
        outputs: [], outputNames: [], outputNode: true,
        run: { inputs, ctx in
            guard case .images(let imgs)? = inputs["images"] as? Value else { throw NodeError("Missing images") }
            let saved = try env.save(imgs, prefix: inputs["filename_prefix"] as? String ?? "ComfyUI", kind: "output", ctx: ctx)
            return NodeResult(outputs: [], ui: ["images": saved])
        }))
    defs.append(NodeDef(
        name: "PreviewImage", displayName: "Preview Image", category: "image", pythonModule: "nodes",
        description: "Saves the input images to your ComfyUI temp directory.",
        required: [("images", ["IMAGE"])],
        hidden: [("prompt", "PROMPT"), ("extra_pnginfo", "EXTRA_PNGINFO")],
        outputs: [], outputNames: [], outputNode: true,
        run: { inputs, ctx in
            guard case .images(let imgs)? = inputs["images"] as? Value else { throw NodeError("Missing images") }
            let saved = try env.save(imgs, prefix: "ComfyUI_temp_" + UUID().uuidString.prefix(5).lowercased(), kind: "temp", ctx: ctx)
            return NodeResult(outputs: [], ui: ["images": saved])
        }))

    defs += suiteHelperNodes(env: env)
    defs += containerNodes(env: env)
    defs += sdxlAdapterNodes(env: env)
    defs += krea2Nodes(env: env, loras: Array(loras.dropFirst()))
    defs += krea2ControlNodes(env: env, loras: Array(loras.dropFirst()))
    defs += ltxNodes(env: env)
    defs += ltxFaceNodes(env: env, loras: Array(loras.dropFirst()))
    defs += ggufNodes(env: env)
    defs += upscaleNodes(env: env)
    defs += inpaintCropStitchNodes()
    defs.append(qwen21InpaintNode())
    defs.append(mossInpaintNode())
    defs.append(maskCropNode())
    defs += mossNodes(env: env, loras: loras)
    defs += vhsNodes(env: env)
    defs.append(sdmlxCreateVideoNode(env: env))

    // MARK: Sampler zoo
    // The SDMLX sampler menus are short; the zoo node holds every sampler and scheduler and replaces both menus.
    for i in defs.indices where defs[i].name.hasPrefix("SDMLX_") && defs[i].required.contains(where: { $0.0 == "sampler_name" }) {
        defs[i].optional.append(("sampler_zoo", ["sdmlx_sampler_zoo", [
            "tooltip": "Sampler Zoo overrides sampler_name and scheduler on this node."]]))
        defs[i].looseCombos.formUnion(["sampler_name", "scheduler"])  // zoo names in older workflows keep running
        let run = defs[i].run
        defs[i].run = { inputs, ctx in
            guard case .data(let d)? = inputs["sampler_zoo"] as? Value, let pick = d as? [String: String] else { return try run(inputs, ctx) }
            return try run(inputs.merging(pick) { $1 }, ctx)
        }
    }
    // Append mask controls after sampler_zoo to preserve workflow input order.
    for i in defs.indices {
        switch defs[i].name {
        case "SDMLX_HiresFix":
            defs[i].optional += upscaleMaskInputs
        case "SDMLX_TiledUpscale":
            defs[i].optional += upscaleMaskInputs
            KreaTurboSteps.install(on: &defs[i])
        case "SDMLX_InpaintDetailer":
            KreaTurboSteps.install(on: &defs[i])
        default: break
        }
    }
    defs.append(NodeDef(
        name: "SDMLX_SamplerZoo", displayName: "🍏 SDMLX Sampler-Zoo", category: "SDMLX/Sampling", pythonModule: "custom_nodes.sdmlx",
        description: "Choose from all samplers and schedulers. Connect this node to sampler_zoo on an SDMLX KSampler to "
            + "override its sampler_name and scheduler. Use bong_tangent only with flow models such as Krea 2, Z-Image or FLUX.2. SDXL is unsupported.",
        required: [("sampler_name", [SDXLSampling.allSamplers, ["default": "res_2s"]]),
                   ("scheduler", [SDXLSampling.allSchedulers + [MiniMaxH3Model.nativeScheduler], ["default": "beta57"]])],
        outputs: ["sdmlx_sampler_zoo"], outputNames: ["sampler_zoo"],
        run: { inputs, _ in
            NodeResult(outputs: [.data(["sampler_name": stringInput(inputs, "sampler_name") ?? "euler",
                                        "scheduler": stringInput(inputs, "scheduler") ?? "simple"])])
        }))

    // ComfyUI's own definitions win for these utility nodes (current frontend semantics, e.g. Preview Any's output)
    let core = coreNodes(env: env, loras: loras, llmFolders: qwenFolders, loadSelection: loadSelection)
    let coreFirst: Set<String> = ["ComfySwitchNode", "PreviewAny", "PrimitiveString", "PrimitiveStringMultiline"]
    let coreNames = Set(core.map(\.name))
    defs.removeAll { coreFirst.contains($0.name) && coreNames.contains($0.name) }
    let existing = Set(defs.map(\.name))
    defs += core.filter { !existing.contains($0.name) }
    let configs = qwenFolders.mapValues { $0.url.appending(path: "config.json") }
    for i in defs.indices {
        defs[i].registerModelChoices()
        if defs[i].name == "SDMLX_CLIPLoader" || defs[i].name == "CLIPLoader" {
            defs[i].textEncoderConfigs = configs
        }
    }
    return Dictionary(uniqueKeysWithValues: defs.map { ($0.name, $0) })
}

/// Text encoding for MOSS / Qwen 2.1 (SDMLX_CLIPTextEncode and the Qwen 2.1 conditioning node).
func flowEncode(_ te: FlowTextEncoding, _ text: String) throws -> Value {
    let t0 = Date()
    let c = try te.encodeText(text)
    log(String(format: "  Text (%@): %d Tokens, %.2f s", te.family, c.dim(1), Date().timeIntervalSince(t0)))
    return .flowConditioning(c, family: te.family, info: FlowPromptInfo(prompt: text, encoder: te))
}

/// Decodes a flow latent with a VAELoader VAE or the model's own VAE.
func flowDecode(_ latentValue: Any?, vae vaeValue: Any?, report: Bool = true) throws -> SDXLImages {
    guard case .flowLatent(let l, let family, _)? = latentValue as? Value else { throw NodeError("Missing latent.") }
    let td = Date()
    var images: SDXLImages
    switch vaeValue as? Value {
    case .flowVAE(let v)?:
        guard flowLatentSpace(v.family) == flowLatentSpace(family) else { throw NodeError("Incompatible VAE (received \(v.family), expected \(family)).") }
        images = try v.decodeLatent(l, tileAbovePixels: currentPolicy.tiledDecodeAbovePixels)
    case .flow(let ref)?:
        guard flowLatentSpace(ref.model.family) == flowLatentSpace(family) else { throw NodeError("The VAE is incompatible with the model.") }
        images = try ref.model.decode(l)
    default:
        throw NodeError("This latent requires a VAE from its model family (\(family)).")
    }
    if report { log(String(format: "  VAE-Decode: %.2f s, peak %@", Date().timeIntervalSince(td), gbString(peakMonitor.take()))) }
    return images
}

/// The source image can come from any model. Only the sampling inputs must match.
private func validateFlowUpscale(_ inputs: [String: Any], model: FlowImageModel) throws {
    for key in ["positive", "negative"] {
        guard case .flowConditioning(_, let family, _, _)? = inputs[key] as? Value, family == model.family else {
            throw NodeError("\(model.displayName) upscaling requires \(key) from the \(model.displayName) text encoder.")
        }
    }
    switch inputs["mlx_vae"] as? Value {
    case .flowVAE(let vae)? where flowLatentSpace(vae.family) == flowLatentSpace(model.family): break
    case .flow(let ref)? where flowLatentSpace(ref.model.family) == flowLatentSpace(model.family): break
    default: throw NodeError("Connect the \(model.displayName) VAE to the upscaler.")
    }
}

private func upscaleSource(_ image: SDXLImages, _ inputs: [String: Any], width: Int, height: Int) -> SDXLImages {
    let method = TorchResize.Method(rawValue: inputs["resize_method"] as? String ?? "") ?? .lanczos
    if method == .lanczos { return image.resized(width: width, height: height) }
    let resized = TorchResize.resize(image.unitFloat, width: width, height: height, method, center: false)
    let pixels = (clip(resized, min: 0, max: 1) * 255).round().asType(.uint8)
    eval(pixels)
    return SDXLImages(pixels: pixels)
}

private func kreaTiledUpscale(_ ref: FlowRef, _ inputs: [String: Any], _ ctx: NodeContext,
                              image: SDXLImages, width: Int, height: Int) throws -> NodeResult {
    guard inputs["mlx_controlnet"] == nil else {
        throw NodeError("Tile ControlNet is for SDXL. Disconnect mlx_controlnet when upscaling with Krea 2.")
    }
    try validateFlowUpscale(inputs, model: ref.model)
    let up = upscaleSource(image, inputs, width: width, height: height)
    if (asDouble(inputs["denoise"]) ?? 1) <= 0 { return NodeResult(outputs: [.images(up)]) }
    let mask = try upscaleMask(inputs, width: width, height: height, batch: up.count, factor: ref.model.latentFactor)
    let seed = asUInt64(inputs["seed"]) ?? 0
    // Align spatial controls once. Resizing the whole control to each tile repeats the subject.
    let control = ref.krea2Control?.latents.map { z in
        TorchResize.resize(z.transposed(0, 2, 3, 1), width: width / 8, height: height / 8,
                           .bilinear, center: false).transposed(0, 3, 1, 2)
    }
    let decoded = try SDXLImages.renderTiles(width: width, height: height, batch: up.count,
        tileSize: asInt(inputs["tile_size"]) ?? 1024, overlap: asInt(inputs["tile_overlap"]) ?? 128) { tile in
        log("  Krea 2 Tiled Upscale: tile \(tile.index + 1)/\(tile.total)")
        guard let (z, family) = try flowEncode(tile.crop(up), vae: inputs["mlx_vae"]) else {
            throw NodeError("Tiled Upscale requires the Krea 2 VAE.")
        }
        var sampling = inputs
        sampling["latent_image"] = Value.flowLatent(z, family: family)
        sampling["seed"] = NSNumber(value: seed &+ UInt64(tile.index))
        var local = ref
        if let control { local.krea2Control?.latents = tile.cropFlowLatent(control, factor: 8) }
        var context = ctx
        context.progress = { done, steps in ctx.progress(tile.index * steps + done, tile.total * steps) }
        let result = try flowSample(local, sampling, context, upscaleMask: mask?.tile(x: tile.x, y: tile.y))
        if case .images(let rendered)? = result.outputs[0] { return rendered }
        return try flowDecode(result.outputs[1], vae: inputs["mlx_vae"])
    }
    return NodeResult(outputs: [.images(mask?.protectingBlack(decoded, source: up) ?? decoded)])
}

struct HiresDecode {
    let tiled: Bool
    let size: Int
    let overlap: Int

    init(_ inputs: JSON, width: Int, height: Int) {
        let mode = inputs["decode_mode"] as? String ?? "auto"
        tiled = mode == "tiled" || (mode == "auto" && width * height >= 2_500_000)
        size = min(2048, max(512, asInt(inputs["decode_tile_size"]) ?? 1024)) / 64 * 64
        overlap = min(size - 64, max(0, asInt(inputs["decode_overlap"]) ?? 128)) / 64 * 64
    }
}

/// Keep sizing, source resampling, mask and decode policy independent of the sampler family.
private func runHiresFix(_ inputs: JSON, _ ctx: NodeContext, patches: [String: URL]) throws -> NodeResult {
    guard case .images(let img)? = inputs["image"] as? Value else { throw NodeError("Missing image.") }
    let flow = flowInput(inputs, "mlx_model")
    if let flow {
        guard ["moss-image", "krea2"].contains(flow.model.family) else {
            throw NodeError("Hires Fix supports SDXL, MOSS Image and Krea 2.")
        }
        try validateFlowUpscale(inputs, model: flow.model)
    }
    let custom = asBool(inputs["custom_size"]) == true
    let (w, h) = hiresTarget(img, factor: custom ? nil : (asDouble(inputs["scale_factor"]) ?? 1.5),
                             customW: asInt(inputs["custom_width"]) ?? 1536, customH: asInt(inputs["custom_height"]) ?? 1536, multiple: 16)
    guard w * h <= 4_500_000 else {
        throw NodeError("Hires Fix: \(w)×\(h) exceeds 4.5 MP. Reduce the size or use Tiled Upscale with SDXL or Krea 2.")
    }
    let decode = HiresDecode(inputs, width: w, height: h)
    let up = upscaleSource(img, inputs, width: w, height: h)
    let mask = try upscaleMask(inputs, width: w, height: h, batch: img.count, factor: flow?.model.latentFactor ?? 8)
    logHiresFix(img, w, h, masked: mask != nil)
    guard let ref = flow else {
        let model = try modelInput(inputs, "mlx_model")
        let vae = try modelInput(inputs, "mlx_vae")
        guard case .conditioning(let pos)? = inputs["positive"] as? Value,
              case .conditioning(let neg)? = inputs["negative"] as? Value else {
            throw NodeError("Connect SDXL conditioning to positive and negative.")
        }
        var options = try samplerOptions(inputs, model: model, patches: patches)
        options.upscaleMask = mask
        let (out, latent) = try model.model.hiresFix(
            resized: up, vae: vae.model, positive: pos, negative: neg, options: options, decodeTiled: decode.tiled,
            tilePixels: decode.size, overlapPixels: decode.overlap, progress: ctx.progress, preview: previewSender(inputs, ctx))
        return NodeResult(outputs: [.images(out), .latent(latent)])
    }
    guard let (z, family) = try flowEncode(up, vae: inputs["mlx_vae"]) else {
        throw NodeError("Hires Fix requires a matching VAE for \(ref.model.displayName).")
    }
    var sampling = inputs
    sampling["latent_image"] = Value.flowLatent(z, family: family)
    var result = try flowSample(ref, sampling, ctx, upscaleMask: mask, hiresDecode: decode)
    if let mask, case .images(let decoded)? = result.outputs[0] {
        result.outputs[0] = .images(mask.protectingBlack(decoded, source: up))
    }
    return result
}

/// The memory policy of the most recently loaded model (for standalone VAEs).
nonisolated(unsafe) var currentPolicy = MemoryPolicy.balanced

/// KSampler for MOSS Image, Qwen Image 2.1 and Z-Image (SDMLX_KSampler and the core KSampler).
func flowSample(_ ref: FlowRef, _ inputs: [String: Any], _ ctx: NodeContext, upscaleMask: UpscaleDenoise? = nil,
                qwenDetailMask: MLXArray? = nil, hiresDecode: HiresDecode? = nil) throws -> NodeResult {
    let model = ref.model
    currentPolicy = model.policy
    guard case .flowConditioning(let pos, let family, let posRefs, let posInfo)? = inputs["positive"] as? Value, family == model.family else {
        throw NodeError("Connect text encoded for the \(model.displayName) model to positive.")
    }
    var neg: MLXArray?
    var negRefs: [MLXArray] = [], negInfo: FlowPromptInfo?
    if case .flowConditioning(let n, let f, let r, let i)? = inputs["negative"] as? Value, f == model.family { neg = n; negRefs = r; negInfo = i }
    var width = 0, height = 0, batch = 1
    var source: MLXArray?, mask: MLXArray?
    switch inputs["latent_image"] as? Value {
    case .latent(let latent)?:
        width = latent.width; height = latent.height; batch = latent.batch
        if latent.noiseMask != nil { throw NodeError("Inpainting with \(model.displayName) requires VAE Encode (for Inpainting) or Set Latent Noise Mask.") }
    case .flowLatent(let l, let family, let m)?:
        guard flowLatentSpace(family) == flowLatentSpace(model.family) else { throw NodeError("This latent comes from a different model family (\(family)).") }
        source = l; mask = m
        width = l.dim(3) * model.latentFactor; height = l.dim(2) * model.latentFactor; batch = l.dim(0)
    default:
        throw NodeError("Missing latent_image.")
    }
    if inputs["speed_patch_input"] != nil {
        throw NodeError("The speed patch input is unavailable in Swift. Use the dropdown menu.")
    }
    var ref = ref
    var o = SampleOptions()
    o.upscaleMask = upscaleMask
    var sigmasOverride: [Float]?
    if case .sigmas(let s)? = inputs["__sigmas"] as? Value { sigmasOverride = s; }
    // SDMLX speed patches of the flow families: distilled LoRA (+ student schedule)
    var baseTailFrom: Float?  // Viggle 9-step: the last two steps run without the Turbo LoRA
    let patchName = inputs["speed_patch"] as? String ?? "None"
    // A Turbo merge replaces the adapter, not its eight-step schedule. Leave
    // external curves, other step counts and partial denoise under user control.
    let turboID = CheckpointConversion.qwenTurboID
    let hasTurbo = (model as? Qwen21Model)?.mergedSpeedPatch == turboID
    if hasTurbo {
        ref.loras = try ref.loras.filter { spec in
            guard let meta = (try? BlockStream(url: URL(fileURLWithPath: spec.path)))?.metadata,
                  CheckpointConversion.isQwenTurboAdapter(meta) else { return true }
            guard spec.schedule == nil else {
                throw NodeError("Turbo r128 is already merged. Choose the original Qwen checkpoint to schedule its strength.")
            }
            log("  Qwen 2.1: skipping Turbo r128 already merged in checkpoint.")
            return false
        }
    }
    if hasTurbo, let profile = Environment.qwen21Profiles.first(where: { $0.asset == turboID }),
       patchName == "None" || patchName == profile.label {
        if patchName != "None" { log("  Qwen 2.1: Turbo r128 is already merged. Patch strength is fixed.") }
        if sigmasOverride == nil, asInt(inputs["steps"]) == profile.steps,
           (asDouble(inputs["denoise"]) ?? 1) >= 0.9999, let asset = Environment.qwen21Assets[turboID] {
            sigmasOverride = asset.sigmas + [0]
            log("  Qwen 2.1: merged Turbo r128, using the 8-step sigma curve.")
        }
    } else if patchName != "None" {
        guard let p = ctx.env.flowSpeedPatches()[patchName] else {
            throw NodeError("Speed patch \(patchName) is missing or incompatible with \(model.displayName).")
        }
        guard p.family == model.family else {
            throw NodeError("Speed patch \(patchName) is incompatible with \(model.displayName).")
        }
        let strength = asDouble(inputs["patch_strength"]) ?? 1
        let steps = asInt(inputs["steps"]) ?? 0
        // A speed patch is a preset, not a lock: its own sigma curve is used when the steps match the patch
        // (and no external sigmas are connected); otherwise it runs as a plain LoRA with the chosen scheduler.
        let ownCurve = p.schedule != "comfy_simple" && steps == p.steps && sigmasOverride == nil
        if !ownCurve {
            if strength != 0 { ref.loras.append(LoRASpec(path: p.lora.path, strength: Float(strength))) }
            if p.schedule != "comfy_simple" {
                log("  Note: \(patchName) is designed for \(p.steps ?? 0) steps. "
                    + (sigmasOverride != nil ? "With connected sigmas" : "With \(steps) steps")
                    + " it runs as a regular LoRA with the selected scheduler.")
            }
        } else {
            let cfg = asBool(inputs["force_no_cfg"]) == true ? 1 : asDouble(inputs["cfg"]) ?? 1
            if cfg != 1 { log("  Note: \(patchName) is designed for CFG 1 (current value: \(cfg)).") }
            if strength != 0 { ref.loras.append(LoRASpec(path: p.lora.path, strength: Float(strength))) }
            let mu = 0.5 + Double((width / 16) * (height / 16) - 256) * 0.4 / Double(8192 - 256)
            func shifted(_ n: [Double]) -> [Double] { n.map { exp(mu) / (exp(mu) + (1 / $0 - 1)) } }
            var nodes: [Double]
            switch p.schedule {
            case "custom_dynamic": nodes = shifted(p.sigmas.map(Double.init))
            case "custom_fixed": nodes = p.sigmas.map(Double.init)
            case "viggle_6step": nodes = shifted([1, 0.9375, 0.875, 0.75, 0.5, 0.25])
            case "pruna_8step": nodes = [1, 14.0 / 15, 6.0 / 7, 10.0 / 13, 2.0 / 3, 6.0 / 11, 0.4, 2.0 / 9]
            case "viggle_9step": nodes = shifted([1, 0.9583, 0.9167, 0.875, 0.75, 0.5, 0.25, 1.0 / 6, 1.0 / 12])
            default: throw NodeError("Unknown speed patch schedule \(p.schedule).")
            }
            sigmasOverride = nodes.map { Float($0) } + [0]
            if p.schedule == "viggle_9step" { baseTailFrom = Float(nodes[7]) }
        }
        log("  Speed Patch: \(patchName)")
    }
    o.steps = sigmasOverride.map { max(1, $0.count - 1) } ?? asInt(inputs["steps"]) ?? 25
    o.cfg = Float(asDouble(inputs["cfg"]) ?? 1)
    if asBool(inputs["force_no_cfg"]) == true { o.cfg = 1 }
    o.seed = asUInt64(inputs["seed"]) ?? 0
    o.sampler = stringInput(inputs, "sampler_name") ?? "euler"
    o.scheduler = stringInput(inputs, "scheduler") ?? model.defaultScheduler
    o.denoise = asDouble(inputs["denoise"]) ?? 1
    if model is Flux3Model {
        guard source == nil else {
            throw NodeError("Use an empty target latent for FLUX 3. Connect the encoded image to positive conditioning via Reference Latent.")
        }
        guard o.cfg == 1 else { throw NodeError("Use CFG 1 for FLUX 3 Klein Distilled.") }
    }
    ctx.env.releaseTextEncodersForSampling(model, pixels: Double(width) * Double(height) * Double(batch))
    // SDMLX Krea 2 reference patches
    if let krea = model as? Krea2Model {
        krea.referencePlan = try ref.krea2Plan?.references(conditionRefs: posRefs.isEmpty ? negRefs : posRefs, width: width, height: height)
    }
    defer { (model as? Krea2Model)?.referencePlan = nil; (model as? Krea2Model)?.control = nil }
    if let krea = model as? Krea2Model {
        krea.control = nil
        if let c = ref.krea2Control, let latents = c.latents {
            do { krea.control = try Krea2ControlInput(lora: c.lora, latents: latents) } catch let e as SDXLError { throw NodeError(e.localizedDescription) }
        } else if let l = ref.loras.first(where: { Krea2ControlInput.isControlLoRA(URL(fileURLWithPath: $0.path)) }) {
            throw NodeError("\((l.path as NSString).lastPathComponent) is a Control LoRA and requires a control image. Connect Krea2 Control LoRA Loader, Krea2 Control Image Encode and Krea2 Control Apply.")
        }
    }
    if let moss = model as? MossModel {
        moss.conditioning = (posInfo?.moss, negInfo?.moss)
        let guidance = ref.guidance
        moss.controlSigma = { guidance.percentToSigma(moss, $0) }
        if !(posRefs.isEmpty && negRefs.isEmpty) {
            let edit = posInfo?.moss?.references != nil || negInfo?.moss?.references != nil
            guard edit || ref.anyPaintCache != nil else {
                throw NodeError("MOSS AnyPaint requires SDMLX MOSS AnyPaint Model Patch after the LoRA loader.")
            }
            moss.cacheReference = ref.anyPaintCache ?? true
        }
    }
    defer { (model as? MossModel)?.conditioning = (nil, nil); (model as? MossModel)?.controlSigma = nil }
    if let qwen = model as? Qwen21Model, !(posRefs.isEmpty && negRefs.isEmpty) {
        let slots = posInfo?.slots ?? []
        guard slots.count == posRefs.count, negRefs.isEmpty || negRefs.count == posRefs.count else {
            throw NodeError("Qwen 2.1: connect reference images directly to Text Encode Qwen Image 2.1.")
        }
        if source != nil || mask != nil || o.denoise < 1 {
            throw NodeError("Qwen 2.1 with reference images requires denoise 1 and the empty latent from the text encoder node.")
        }
        // Only the detailer guarantees [original crop, mask image, optional references].
        // Reuse the first VAE encoding for per-step protection without changing the
        // reference slots or accepting arbitrary input latents for Qwen edits.
        if let qwenDetailMask {
            guard posRefs.count >= 2, qwenDetailMask.shape == [1, height, width],
                  posRefs[0].shape == [1, model.latentChannels, height / model.latentFactor, width / model.latentFactor] else {
                throw NodeError("Qwen 2.1 Inpaint: the soft mask and reference crop must match the sampling size.")
            }
            source = posRefs[0]
            mask = qwenDetailMask
            ref.guidance.differential = max(0, min(1, asDouble(inputs["soft_mask_strength"]) ?? 1))
        }
        qwen.referenceSlots = slots
    }
    do {
        if let moss = model as? MossModel {
            ref.loras = try MossSpeedCache.prepare(moss, specs: ref.loras, progress: ctx.progress)
        }
        let (applied, unmatched) = try model.setLoRAs(ref.loras)
        if !ref.loras.isEmpty {
            log("  LoRA: \(ref.loras.count) file(s), " + (applied < 0 ? "already loaded" : "\(applied) modules")
                + (unmatched > 0 ? ", \(unmatched) unmatched" : ""))
        }
    } catch let e as SDXLError {
        if case .interrupted = e { throw e }
        throw NodeError(e.localizedDescription)
    }
    if let moss = model as? MossModel, !moss.hasControlAdapter, posInfo?.moss?.controls.isEmpty == false {
        log("  MOSS Color/Depth Control requires the moss_image_color_depth_control LoRA to take effect.")
    }
    // SDMLX_KSampler has a preview switch; the core KSampler previews like ComfyUI (latent2rgb)
    let preview = livePreview(inputs, ctx, space: model.family == "ideogram4" ? "flux2" : model.family, own: inputs["mlx_vae"] == nil || asBool(inputs["preview"]) == true)
    let t0 = Date()
    let out: MLXArray
    var stepsPerImage = 0
    do {
        out = try FlowSampler.sample(model, positive: pos, negative: neg, width: width, height: height,
                                     batch: batch, options: o, guidance: ref.guidance, positiveRefs: posRefs, negativeRefs: negRefs,
                                     progress: { done, total in
                                         stepsPerImage = total / batch
                                         return ctx.progress(done, total)
                                     },
                                     preview: preview, source: source, mask: mask,
                                     sigmasOverride: sigmasOverride, addNoise: asBool(inputs["__add_noise"]) ?? true,
                                     onSigma: baseTailFrom.map { from in
                                         var tail = false
                                         return { sigma in
                                             let wantTail = sigma <= from + 1e-6
                                             if wantTail != tail {  // also back to Turbo for the next batch image
                                                 tail = wantTail
                                                 _ = try? model.setLoRAs(wantTail ? Array(ref.loras.dropLast()) : ref.loras)
                                             }
                                         }
                                     })
    } catch let e as SDXLError {
        if case .interrupted = e { throw e }
        throw NodeError(e.localizedDescription)
    }
    let secs = Date().timeIntervalSince(t0)
    log(String(format: "  %@ %@/%@ %d steps: %.2f s (%.2f s/step), peak %@", model.displayName, o.sampler, o.scheduler,
               stepsPerImage, secs, secs / Double(max(1, stepsPerImage * batch)), gbString(peakMonitor.take())))
    let latentOut = Value.flowLatent(out, family: model.family)
    // SDMLX_KSampler has [IMAGE, latent]; the core KSampler only [LATENT]
    if inputs["mlx_vae"] == nil { return NodeResult(outputs: [latentOut]) }
    var images: Value?
    if ctx.usedOutputs.contains(0) {
        if let decode = hiresDecode, decode.tiled {
            // Hires Fix samples once. Only the VAE decode is split into tiles.
            let decodeStart = Date()
            var tiles = 0
            let decoded = try SDXLImages.renderTiles(width: width, height: height, batch: batch,
                tileSize: decode.size, overlap: decode.overlap) { tile in
                let part = Value.flowLatent(tile.cropFlowLatent(out, factor: model.latentFactor), family: model.family)
                tiles += 1
                return try flowDecode(part, vae: inputs["mlx_vae"], report: false)
            }
            log(String(format: "  VAE-Decode: %d tiles · %.2f s · peak %@", tiles, Date().timeIntervalSince(decodeStart), gbString(peakMonitor.take())))
            images = .images(decoded)
        } else {
            images = .images(try flowDecode(latentOut, vae: inputs["mlx_vae"]))
        }
    }
    return NodeResult(outputs: [images, latentOut])
}
