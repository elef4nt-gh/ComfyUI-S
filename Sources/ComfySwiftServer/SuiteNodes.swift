// Smaller SDMLX Suite nodes: prompt bank and switcher, number picker, VAE loader, conditioning zero-out, mask blur,
// image loading with scaling. Definitions follow the suite's Python INPUT_TYPES.

import Foundation
import MLX
import SDXLEngine

func suiteHelperNodes(env: Environment) -> [NodeDef] {
    var defs: [NodeDef] = []
    let module = "custom_nodes.sdmlx"

    defs.append(NodeDef(
        name: "SDMLX_PromptSlotSwitcher", displayName: "🍏 SDMLX Prompt Switcher", category: "SDMLX/Utilities", pythonModule: module,
        required: [("slot", ["INT", ["default": 1, "min": 1, "max": 5, "step": 1]])]
            + (1 ... 5).map { ("prompt_\($0)", ["STRING", ["multiline": true, "default": ""]] as [Any]) },
        outputs: ["STRING"], outputNames: ["prompt"],
        run: { inputs, _ in
            let i = max(1, min(5, asInt(inputs["slot"]) ?? 1))
            return NodeResult(outputs: [.string(stringInput(inputs, "prompt_\(i)") ?? "")])
        }))

    defs.append(NodeDef(
        name: "SDMLX_LoadPrompt", displayName: "🍏 SDMLX Load Prompt", category: "SDMLX/Utilities", pythonModule: module,
        description: "Workflow-local prompt bank; the frontend shows only the selected editor. "
            + "A number connected to prompt_number (1 to 10) chooses the prompt instead of the menu; 0 keeps the menu's choice.",
        required: [("prompt", [(1 ... 10).map(String.init), ["default": "1", "socketless": true]])]
            + (1 ... 10).map { ("prompt_\($0)", ["STRING", ["multiline": true, "default": "", "socketless": true]] as [Any]) },
        // ComfyUI-S: socket only (INT, like ComfyUI's number outputs), e.g. from a switch or an Int node
        optional: [("prompt_number", ["INT", ["forceInput": true, "min": 0, "max": 10,
                                              "tooltip": "Prompt number (1–10). A connected value overrides the menu selection. Use 0 to follow the menu."]])],
        outputs: ["STRING"], outputNames: ["prompt"],
        run: { inputs, _ in
            if inputs["prompt_number"] != nil, asInt(inputs["prompt_number"]) != 0 {
                guard let n = asInt(inputs["prompt_number"]), (1 ... 10).contains(n) else {
                    throw NodeError("prompt_number must be 0–10. Use 0 for the menu selection (received: \(asInt(inputs["prompt_number"]).map(String.init) ?? "keine Zahl")).")
                }
                return NodeResult(outputs: [.string(stringInput(inputs, "prompt_\(n)") ?? "")])
            }
            let sel = stringInput(inputs, "prompt") ?? asInt(inputs["prompt"]).map(String.init) ?? "1"
            guard let n = Int(sel), (1 ... 10).contains(n) else { throw NodeError("Choose prompt 1 to 10.") }
            return NodeResult(outputs: [.string(stringInput(inputs, "prompt_\(n)") ?? "")])
        }))

    defs.append(NodeDef(
        name: "SDMLX_NumberPicker", displayName: "🍏 SDMLX Number Picker", category: "SDMLX/Utilities", pythonModule: module,
        required: [
            ("selected", [["20", "25", "30"], ["default": "20"]]),
            ("edit_values", ["BOOLEAN", ["default": false]]),
            ("values", ["STRING", ["default": "20, 25, 30", "multiline": false]]),
        ],
        outputs: ["INT", "FLOAT"], outputNames: ["int", "float"],
        looseCombos: ["selected"],
        run: { inputs, _ in
            // values: numbers separated by space, comma or semicolon; the selected label, else the first value
            var parsed: [(String, Double)] = []
            for token in (stringInput(inputs, "values") ?? "").split(whereSeparator: { " ,;\t\n".contains($0) }) {
                let label = String(token)
                if let v = Double(label), v.isFinite, !parsed.contains(where: { $0.0 == label }) { parsed.append((label, v)) }
            }
            if parsed.isEmpty { parsed = [("0", 0)] }
            let sel = stringInput(inputs, "selected") ?? asDouble(inputs["selected"]).map { String($0) } ?? ""
            let value = parsed.first { $0.0 == sel }?.1 ?? Double(sel).flatMap { $0.isFinite ? $0 : nil } ?? parsed[0].1
            return NodeResult(outputs: [.int(Int(value.rounded())), .float(value)])
        }))

    defs.append(NodeDef(
        name: "SDMLX_VAELoader", displayName: "🍏 SDMLX VAE Loader", category: "SDMLX/Loaders", pythonModule: module,
        required: [("vae_name", [env.files(below: env.vaeDir, extensions: ["safetensors", "gguf"])])],
        outputs: ["mlx_vae"], outputNames: ["mlx_vae"],
        looseCombos: ["vae_name"],
        run: { inputs, _ in
            NodeResult(outputs: [.flowVAE(try env.loadFlowVAE(stringInput(inputs, "vae_name") ?? ""))])
        }))

    defs.append(NodeDef(
        name: "SDMLX_ConditioningZeroOut", displayName: "🍏 SDMLX Conditioning Zero Out", category: "SDMLX/Conditioning", pythonModule: module,
        required: [("conditioning", ["mlx_conditioning"])],
        outputs: ["mlx_conditioning"], outputNames: ["conditioning"],
        run: { inputs, _ in
            switch inputs["conditioning"] as? Value {
            case .flowConditioning(let c, let f, let r, let info)?: return NodeResult(outputs: [.flowConditioning(zeros(like: c), family: f, refs: r, info: info.map { FlowPromptInfo(slots: $0.slots, moss: $0.moss) })])
            case .conditioning(let c)?:
                var z = SDXLConditioning(context: zeros(like: c.context), pooled: zeros(like: c.pooled), text: "")
                z.controls = c.controls
                return NodeResult(outputs: [.conditioning(z)])
            default: throw NodeError("Missing conditioning")
            }
        }))

    defs.append(NodeDef(
        name: "SDMLX_GaussianBlurMask", displayName: "🍏 SDMLX Gaussian Blur Mask", category: "SDMLX/Mask", pythonModule: module,
        required: [
            ("mask", ["MASK"]),
            ("kernel_size", ["INT", ["default": 10, "min": 0, "max": 100, "step": 1]]),
            ("sigma", ["FLOAT", ["default": 10.0, "min": 0.1, "max": 100.0, "step": 0.1]]),
        ],
        outputs: ["MASK"], outputNames: ["MASK"],
        run: { inputs, _ in
            guard case .mask(var m)? = inputs["mask"] as? Value else { throw NodeError("Missing mask") }
            if m.ndim == 2 { m = m.expandedDimensions(axis: 0) }
            let k = asInt(inputs["kernel_size"]) ?? 10, s = asDouble(inputs["sigma"]) ?? 10
            let out = concatenated((0 ..< m.dim(0)).map { MaskOps.gaussian(m[$0 ..< $0 + 1].asType(.float32), amount: k, sigma: s) }, axis: 0)
            return NodeResult(outputs: [.mask(out)])
        }))

    /// Loads an input image (annotated names like ComfyUI) and scales it like SDMLX_LoadImageAdvanced.
    func loadScaled(_ inputs: [String: Any], mode: String, megapixels: Double, maxSide: Int, allowUpscale: Bool,
                    width: Int, height: Int, scaleBy: Double, multiple: Int) throws -> NodeResult {
        let url = try LibraryBrowser.selectedImage(env, inputs["image"] as? String ?? "")
        let (img, mask) = try SDXLImages.load(url: url)
        let ow = img.width, oh = img.height
        func align(_ v: Double) -> Int {
            let v = max(1, Int(v.rounded())), m = max(1, multiple)
            return m <= 1 ? v : max(m, v - v % m)
        }
        var tw = ow, th = oh
        func scaled(_ f0: Double) {
            let f = allowUpscale ? f0 : min(1, f0)
            if f == 1 { return }
            tw = align(Double(ow) * f); th = align(Double(oh) * f)
        }
        switch mode {
        case "megapixels": scaled((max(1, megapixels * 1024 * 1024) / Double(ow * oh)).squareRoot())
        case "max_side": scaled(Double(max(1, maxSide)) / Double(max(ow, oh)))
        case "fixed": tw = align(Double(width)); th = align(Double(height))
        case "scale_by": scaled(max(0.01, scaleBy))
        default: break
        }
        let out = resized(img, width: tw, height: th, method: stringInput(inputs, "upscale_method") ?? "lanczos")
        let m = MaskOps.fit(mask, width: tw, height: th)
        return NodeResult(outputs: [.images(out), .mask(m), .int(tw), .int(th)])
    }

    let methods = ["nearest-exact", "bilinear", "area", "bicubic", "lanczos"]
    defs.append(NodeDef(
        name: "SDMLX_LoadImageAdvanced", displayName: "🍏 SDMLX Load Image Advanced", category: "SDMLX/Image", pythonModule: module,
        required: [
            ("image", imageUploadSpec),
            ("scale_mode", [["original", "megapixels", "max_side", "fixed", "scale_by"], ["default": "original"]]),
            ("upscale_method", [methods, ["default": "lanczos"]]),
            ("mask_method", [methods, ["default": "nearest-exact"]]),
            ("megapixels", ["FLOAT", ["default": 1.0, "min": 0.01, "max": 64.0, "step": 0.01]]),
            ("max_side", ["INT", ["default": 1024, "min": 1, "max": 8192, "step": 1]]),
            ("allow_upscale", ["BOOLEAN", ["default": false]]),
            ("width", ["INT", ["default": 1024, "min": 1, "max": 8192, "step": 1]]),
            ("height", ["INT", ["default": 1024, "min": 1, "max": 8192, "step": 1]]),
            ("scale_by", ["FLOAT", ["default": 1.0, "min": 0.01, "max": 8.0, "step": 0.01]]),
            ("multiple", ["INT", ["default": 1, "min": 1, "max": 128, "step": 1]]),
        ],
        outputs: ["IMAGE", "MASK", "INT", "INT"], outputNames: ["image", "mask", "width", "height"],
        looseCombos: ["image"],
        run: { inputs, _ in
            try loadScaled(inputs, mode: stringInput(inputs, "scale_mode") ?? "original", megapixels: asDouble(inputs["megapixels"]) ?? 1,
                           maxSide: asInt(inputs["max_side"]) ?? 1024, allowUpscale: asBool(inputs["allow_upscale"]) ?? false,
                           width: asInt(inputs["width"]) ?? 1024, height: asInt(inputs["height"]) ?? 1024,
                           scaleBy: asDouble(inputs["scale_by"]) ?? 1, multiple: asInt(inputs["multiple"]) ?? 1)
        }))

    defs.append(NodeDef(
        name: "SDMLX_LoadImageScale", displayName: "🍏 SDMLX Load Image Scale", category: "SDMLX/Image", pythonModule: module,
        required: [
            ("image", imageUploadSpec),
            ("scale_to_mp", ["FLOAT", ["default": 1.0, "min": 0.01, "max": 64.0, "step": 0.01]]),
            ("original_size", ["BOOLEAN", ["default": false]]),
        ],
        outputs: ["IMAGE", "MASK"], outputNames: ["image", "mask"],
        looseCombos: ["image"],
        run: { inputs, _ in
            let r = try loadScaled(inputs, mode: asBool(inputs["original_size"]) == true ? "original" : "megapixels",
                                   megapixels: asDouble(inputs["scale_to_mp"]) ?? 1, maxSide: 1024, allowUpscale: true,
                                   width: 1024, height: 1024, scaleBy: 1, multiple: 16)
            return NodeResult(outputs: Array(r.outputs.prefix(2)))
        }))
    // MARK: FLUX.2 [klein] (SDMLX)
    let flux2Sizes: [(Int, Int)] = [(672, 1568), (688, 1504), (720, 1456), (752, 1392), (800, 1328), (832, 1248), (880, 1184),
                                    (944, 1104), (1024, 1024), (1104, 944), (1184, 880), (1248, 832), (1328, 800), (1392, 752),
                                    (1456, 720), (1504, 688), (1568, 672)]
    defs.append(NodeDef(
        name: "SDMLXFlux2EmptyLatentImage", displayName: "🍏 SDMLX Empty Latent Image (FLUX.2)", category: "SDMLX/Latent", pythonModule: module,
        required: [
            ("width", ["INT", ["default": 1024, "min": 16, "max": 16384, "step": 16]]),
            ("height", ["INT", ["default": 1024, "min": 16, "max": 16384, "step": 16]]),
            ("batch_size", ["INT", ["default": 1, "min": 1, "max": 4096]]),
            ("flux2_dimensions", [["custom"] + flux2Sizes.map { "\($0.0) x \($0.1)" }, ["default": "custom"]]),
        ],
        outputs: ["LATENT,mlx_latent"], outputNames: ["latent"],
        run: { inputs, _ in
            var w = asInt(inputs["width"]) ?? 1024, h = asInt(inputs["height"]) ?? 1024
            let dims = (stringInput(inputs, "flux2_dimensions") ?? "custom").replacingOccurrences(of: " ", with: "").lowercased().split(separator: "x")
            if dims.count == 2, let a = Int(dims[0]), let b = Int(dims[1]) { w = a; h = b }
            let b = max(1, min(64, asInt(inputs["batch_size"]) ?? 1))
            return NodeResult(outputs: [.latent(.empty(width: max(64, w / 16 * 16), height: max(64, h / 16 * 16), batch: b))])
        }))

    defs.append(NodeDef(
        name: "SDMLXFlux2ScaleToMegapixels", displayName: "🍏 SDMLX Scale To Megapixels (FLUX.2)", category: "SDMLX/Image", pythonModule: module,
        required: [
            ("image", ["IMAGE"]),
            ("upscale_method", [methods, ["default": "lanczos"]]),
            ("megapixels", ["FLOAT", ["default": 1.0, "min": 0.01, "max": 16.0, "step": 0.01]]),
            ("resolution_steps", ["INT", ["default": 1, "min": 1, "max": 256]]),
        ],
        outputs: ["IMAGE"], outputNames: ["image"],
        run: { inputs, _ in
            guard case .images(let imgs)? = inputs["image"] as? Value else { throw NodeError("Missing image") }
            return NodeResult(outputs: [.images(scaleToMegapixels(imgs, asDouble(inputs["megapixels"]) ?? 1, steps: asInt(inputs["resolution_steps"]) ?? 1,
                                                                      method: stringInput(inputs, "upscale_method") ?? "lanczos"))])
        }))

    defs.append(NodeDef(
        name: "SDMLXFlux2ReferenceLatent", displayName: "🍏 SDMLX Reference Latent (FLUX.2 / FLUX 3)", category: "SDMLX/Conditioning", pythonModule: module,
        required: [("conditioning", ["mlx_conditioning"]), ("latent", ["LATENT,mlx_latent"])],
        outputs: ["mlx_conditioning"], outputNames: ["conditioning"],
        run: { inputs, _ in
            guard case .flowConditioning(let c, let f, var refs, _)? = inputs["conditioning"] as? Value, flowLatentSpace(f) == "flux2" else {
                throw NodeError("Connect FLUX.2 or FLUX 3 conditioning to Reference Latent.")
            }
            guard case .flowLatent(let l, let lf, _)? = inputs["latent"] as? Value, flowLatentSpace(lf) == "flux2" else {
                throw NodeError("Connect a latent encoded with the FLUX.2 VAE to Reference Latent.")
            }
            refs.append(l)
            return NodeResult(outputs: [.flowConditioning(c, family: f, refs: refs)])
        }))

    defs.append(NodeDef(
        name: "SDMLXFlux2KleinKSampler", displayName: "🍏 SDMLX KSampler (FLUX.2-klein)", category: "SDMLX/Sampling", pythonModule: module,
        required: [
            ("sdmlx_model", ["sdmlx_model"]),
            ("positive", ["mlx_conditioning"]),
            ("negative", ["mlx_conditioning"]),
            ("latent_image", ["LATENT,mlx_latent"]),
            ("seed", ["INT", ["default": 1234567890, "min": 0, "max": seedMax]]),
            ("steps", ["INT", ["default": 20, "min": 1, "max": 100]]),
            ("guidance", ["FLOAT", ["default": 5.0, "min": 0.0, "max": 20.0, "step": 0.1]]),
            ("preview", ["BOOLEAN", ["default": false]]),
        ],
        outputs: ["mlx_latent"], outputNames: ["latent"],
        run: { inputs, ctx in
            guard let ref = flowInput(inputs, "sdmlx_model"), ref.model.family == "flux2" else {
                throw NodeError("SDMLX KSampler (FLUX.2-klein): connect a FLUX.2 Klein model.")
            }
            var w = 1024, h = 1024
            switch inputs["latent_image"] as? Value {
            case .latent(let l)?: w = l.width; h = l.height
            case .flowLatent(let l, _, _)?: w = l.dim(3) * ref.model.latentFactor; h = l.dim(2) * ref.model.latentFactor
            default: break
            }
            var sub = inputs
            sub["cfg"] = asDouble(inputs["guidance"]) ?? 5
            sub["sampler_name"] = "euler"
            sub["__sigmas"] = Value.sigmas(flux2Sigmas(steps: asInt(inputs["steps"]) ?? 20, width: w, height: h))
            sub["__add_noise"] = 1
            let r = try flowSample(ref, sub, ctx)
            return NodeResult(outputs: [r.outputs.last ?? nil])
        }))
    // MARK: FLUX.2 [klein] Enhanced Edit (SDMLX identity lock)
    let enhancedDouble = "0-7:mid_img=0.55"
    let enhancedSingle = "0:mid_img=0.22; 1:mid_img=0.24; 3:mid_img=0.28; 4:mid_img=0.22; 6:mid_img=0.26; 7:mid_img=0.27; 8:mid_img=0.25; 10:mid_img=0.27; 13:mid_img=0.27"
    let advancedKeys: [(String, [Any])] = [
        ("similarity_floor", ["FLOAT", ["default": 0.2, "min": 0.0, "max": 0.95, "step": 0.001]]),
        ("softmax_temperature", ["FLOAT", ["default": 0.07, "min": 0.0001, "max": 0.25, "step": 0.0001]]),
        ("mask_threshold", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01]]),
        ("double_blocks", ["STRING", ["default": enhancedDouble, "multiline": false]]),
        ("single_blocks", ["STRING", ["default": enhancedSingle, "multiline": false]]),
        ("reference_indices", ["STRING", ["default": "all", "multiline": false]]),
        ("active_scale", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 10.0, "step": 0.05]]),
        ("per_token_whiten", ["FLOAT", ["default": 0.0, "min": -1.0, "max": 5.0, "step": 0.05]]),
        ("early_layer_scale", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 5.0, "step": 0.05]]),
        ("mid_layer_scale", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 5.0, "step": 0.05]]),
        ("late_layer_scale", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 5.0, "step": 0.05]]),
        ("debug", ["BOOLEAN", ["default": false]]),
    ]
    defs.append(NodeDef(
        name: "SDMLXFlux2KleinEnhancerAdvanced", displayName: "🍏 SDMLX FLUX.2 Klein Enhancer Advanced", category: "SDMLX/Advanced", pythonModule: module,
        required: advancedKeys,
        outputs: ["flux2_klein_enhancer_config"], outputNames: ["enhancer_advanced"],
        run: { inputs, _ in
            var cfg: [String: Any] = ["type": "flux2_klein_enhancer_config"]
            for (k, _) in advancedKeys {
                switch inputs[k] {
                case let v as Value:
                    switch v { case .string(let s): cfg[k] = s; case .int(let i): cfg[k] = Double(i); case .float(let d): cfg[k] = d; default: break }
                case let x?: cfg[k] = x
                case nil: break
                }
            }
            return NodeResult(outputs: [.string(String(decoding: jsonData(cfg), as: UTF8.self))])
        }))

    var enhancedOptional: [(String, [Any])] = [
        ("enhance_preset", [["native_only", "soft_lock", "mid_lock", "hard_lock"], ["default": "mid_lock"]]),
        ("identity_strength", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05]]),
        ("reference_balance", ["FLOAT", ["default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01]]),
        ("color_anchor_strength", ["FLOAT", ["default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05]]),
        ("mask_behavior", [["focus_only", "zero_unmasked_tokens"], ["default": "focus_only"]]),
        ("preview", ["BOOLEAN", ["default": false]]),
        ("enhancer_advanced", ["flux2_klein_enhancer_config"]),
    ]
    enhancedOptional += (1 ... 8).map { ("reference_image_\($0)", ["IMAGE"] as [Any]) }
    enhancedOptional += (1 ... 8).map { ("subject_mask_\($0)", ["MASK"] as [Any]) }
    var enhanced = NodeDef(
        name: "SDMLXFlux2KleinEnhancedEditSampler", displayName: "🍏 SDMLX FLUX.2 Klein Enhanced Edit Sampler", category: "SDMLX/Sampling",
        pythonModule: module,
        required: [
            ("sdmlx_model", ["sdmlx_model"]),
            ("positive", ["mlx_conditioning"]),
            ("negative", ["mlx_conditioning"]),
            ("latent_image", ["LATENT,mlx_latent"]),
            ("mlx_vae", ["mlx_vae"]),
            ("seed", ["INT", ["default": 1234567890, "min": 0, "max": seedMax]]),
            ("steps", ["INT", ["default": 20, "min": 1, "max": 100]]),
            ("guidance", ["FLOAT", ["default": 5.0, "min": 0.0, "max": 20.0, "step": 0.1]]),
        ],
        outputs: ["mlx_latent"], outputNames: ["latent"],
        run: { inputs, ctx in try flux2EnhancedEdit(inputs, ctx, defaults: (enhancedDouble, enhancedSingle)) })
    enhanced.optional = enhancedOptional
    defs.append(enhanced)
    return defs
}

/// "0-7:mid_img=0.55; 3:0.2" -> block -> strength
func parseEnhancedSchedule(_ text: String, maxBlock: Int) -> [Int: Float] {
    var out: [Int: Float] = [:]
    for row in text.split(separator: ";") {
        let parts = row.split(separator: ":", maxSplits: 1).map { $0.trimmingCharacters(in: .whitespaces) }
        guard parts.count == 2 else { continue }
        var value = parts[1]
        if let eq = value.firstIndex(of: "=") {
            let key = value[..<eq].trimmingCharacters(in: .whitespaces).lowercased()
            guard key == "mid" || key == "mid_img" else { continue }
            value = String(value[value.index(after: eq)...])
        }
        guard let strength = Float(value.trimmingCharacters(in: .whitespaces)) else { continue }
        let range = parts[0].split(separator: "-").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        guard let a = range.first else { continue }
        let b = range.count > 1 ? range[1] : a
        for i in max(0, min(a, b)) ... min(maxBlock, max(a, b)) where min(a, b) <= maxBlock { out[i] = strength }
    }
    return out
}

func flux2EnhancedEdit(_ inputs: [String: Any], _ ctx: NodeContext, defaults: (String, String)) throws -> NodeResult {
    guard let ref = flowInput(inputs, "sdmlx_model"), let model = ref.model as? Flux2Model else {
        throw NodeError("SDMLX FLUX.2 Enhanced Edit: connect a FLUX.2 Klein model.")
    }
    guard case .flowConditioning(var pos, let family, let posRefs, _)? = inputs["positive"] as? Value else {
        throw NodeError("SDMLX FLUX.2 Enhanced Edit: connect a FLUX.2 Klein positive conditioning.")
    }
    var negRefs: [MLXArray] = []
    if case .flowConditioning(_, _, let r, _)? = inputs["negative"] as? Value { negRefs = r }
    // conditioning references (positive, else negative), then the direct reference images
    var refs = posRefs.isEmpty ? negRefs : posRefs
    var masks: [MLXArray?] = Array(repeating: nil, count: refs.count)
    for slot in 1 ... 8 {
        guard case .images(let img)? = inputs["reference_image_\(slot)"] as? Value else { continue }
        guard let (z, f) = try flowEncode(img, vae: inputs["mlx_vae"]), flowLatentSpace(f) == "flux2" else {
            throw NodeError("SDMLX FLUX.2 Enhanced Edit: mlx_vae must be the FLUX.2 VAE.")
        }
        refs.append(z[0 ..< 1])
        if case .mask(let m)? = inputs["subject_mask_\(slot)"] as? Value { masks.append(m) } else { masks.append(nil) }
    }

    // settings: preset, or the advanced node
    var adv: [String: Any] = [:]
    if case .string(let s)? = inputs["enhancer_advanced"] as? Value, let d = s.data(using: .utf8),
       let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] { adv = j }
    func num(_ k: String, _ d: Double) -> Float { Float((adv[k] as? Double) ?? (adv[k] as? NSNumber)?.doubleValue ?? d) }
    func str(_ k: String, _ d: String) -> String { adv[k] as? String ?? d }
    var identity = Float(asDouble(inputs["identity_strength"]) ?? 1)
    var balance = Float(asDouble(inputs["reference_balance"]) ?? 0.5)
    var floor = num("similarity_floor", 0.2), temp = num("softmax_temperature", 0.07)
    var doubles = str("double_blocks", defaults.0), singles = str("single_blocks", defaults.1)
    let preset = adv.isEmpty ? (stringInput(inputs, "enhance_preset") ?? "mid_lock") : "advanced"
    switch preset {
    case "hard_lock": (floor, temp) = (0.04, 0.025); (doubles, singles) = defaults
    case "mid_lock": (floor, temp) = (0.2, 0.07); (doubles, singles) = defaults
    case "soft_lock": (floor, temp) = (0.5, 0.07); (doubles, singles) = defaults
    case "native_only": identity = 0; balance = 0.5; doubles = ""; singles = ""
    default: break
    }
    balance = max(0, min(1, balance))
    let (textScale, refScale): (Float, Float) = balance <= 0.5 ? (balance * 2, 1) : (1, (1 - balance) * 2)
    let counts = refs.map { $0.dim(2) * $0.dim(3) }
    // reference selection: "all" or indices / ranges
    var selected: [Int] = []
    let sel = str("reference_indices", "all").lowercased().trimmingCharacters(in: .whitespaces)
    if !["", "all", "*"].contains(sel) {
        for part in sel.split(whereSeparator: { ";, ".contains($0) }) {
            let r = part.split(separator: "-").compactMap { Int($0) }
            if let a = r.first { for i in min(a, r.last!) ... max(a, r.last!) where i < counts.count { selected.append(i) } }
        }
    }
    // subject masks -> kept reference tokens (bilinear to the token grid, >= threshold)
    let threshold = num("mask_threshold", 1)
    let keep: [[Int32]?] = refs.indices.map { i in
        guard i < masks.count, var m = masks[i] else { return nil }
        if m.ndim == 2 { m = m.expandedDimensions(axis: 0) }
        let g = MaskOps.bilinear(m[0 ..< 1].asType(.float32), height: refs[i].dim(2), width: refs[i].dim(3)).reshaped(-1).asArray(Float.self)
        return g.indices.filter { g[$0] >= threshold }.map(Int32.init)
    }
    let e = Flux2Enhance(refCounts: counts, textLen: pos.dim(1), selected: selected, maskKeep: keep, identityStrength: identity,
                         similarityFloor: max(0, min(0.95, floor)), temperature: temp,
                         doubleMap: parseEnhancedSchedule(doubles, maxBlock: 7), singleMap: parseEnhancedSchedule(singles, maxBlock: 23),
                         textScale: textScale, refScale: refScale)
    e.zeroUnmasked = (stringInput(inputs, "mask_behavior") ?? "focus_only") == "zero_unmasked_tokens"
    e.colorStrength = max(0, min(1, Float(asDouble(inputs["color_anchor_strength"]) ?? 0)))
    if e.colorStrength > 0, let r0 = refs.first { e.colorMeans = r0[0 ..< 1].asType(.float32).mean(axes: [2, 3], keepDims: true) }

    // text controls on the positive prompt (three stacked Qwen layers)
    let active = num("active_scale", 1), whiten = num("per_token_whiten", 0)
    let scales = [num("early_layer_scale", 1), num("mid_layer_scale", 1), num("late_layer_scale", 1)]
    if active != 1 || whiten != 0 || scales != [1, 1, 1] {
        var a = pos.asType(.float32)
        if whiten != 0 { let m = a.mean(axis: 1, keepDims: true); a = m + (a - m) * (1 + whiten) }
        if active != 1 { a = a * active }
        let d = a.dim(-1)
        if d % 3 == 0 {
            a = concatenated((0 ..< 3).map { a[.ellipsis, ($0 * d / 3) ..< (($0 + 1) * d / 3)] * scales[$0] }, axis: -1)
        }
        pos = a.asType(pos.dtype)
    }

    var w = 1024, h = 1024
    switch inputs["latent_image"] as? Value {
    case .latent(let l)?: w = l.width; h = l.height
    case .flowLatent(let l, _, _)?: w = l.dim(3) * model.latentFactor; h = l.dim(2) * model.latentFactor
    default: break
    }
    var sub = inputs
    sub["positive"] = Value.flowConditioning(pos, family: family, refs: refs)
    if case .flowConditioning(let n, let f, _, _)? = inputs["negative"] as? Value { sub["negative"] = Value.flowConditioning(n, family: f, refs: refs) }
    sub["cfg"] = asDouble(inputs["guidance"]) ?? 5
    sub["sampler_name"] = "euler"
    sub["mlx_vae"] = nil
    sub["__sigmas"] = Value.sigmas(flux2Sigmas(steps: asInt(inputs["steps"]) ?? 20, width: w, height: h))
    sub["__add_noise"] = 1
    try model.setEnhance(identity > 0 || textScale != 1 || refScale != 1 || e.zeroUnmasked || e.colorStrength > 0 ? e : nil)
    defer { try? model.setEnhance(nil) }
    log(String(format: "  Enhanced Edit: %d references, preset %@, identity %.2f, balance %.2f", refs.count, preset, identity, balance))
    let r = try flowSample(ref, sub, ctx)
    return NodeResult(outputs: [r.outputs.last ?? nil])
}
