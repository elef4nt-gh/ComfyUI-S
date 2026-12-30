// ComfyUI core nodes (UNETLoader, CLIPLoader, VAELoader, CLIPTextEncode, KSampler, VAEDecode, ...), so the official
// ComfyUI workflows for SDXL, Z-Image, Qwen Image 2.1 and MOSS run unchanged. Their object_info entries are the exact
// ComfyUI definitions (Resources/comfy-core-nodes.json); only the file lists are filled in here.

import Foundation
import MLX
import SDXLEngine

func coreNodes(env: Environment, loras: [String], llmFolders: Environment.QwenFolders,
               loadSelection: @escaping (String) throws -> [Value?]) -> [NodeDef] {
    // ComfyUI's sampler and scheduler menus plus the names the RES4LYF pack adds to them, at the end like there
    func extended(_ text: String, after last: String, _ names: [String]) -> String {
        text.replacingOccurrences(of: "\"\(last)\"", with: ([last] + names).map { "\"\($0)\"" }.joined(separator: ", "))
    }
    guard let file = try? Data(contentsOf: env.configDir.deletingLastPathComponent().appending(path: "comfy-core-nodes.json")),
          case let defsText = extended(extended(String(decoding: file, as: UTF8.self), after: "uni_pc_bh2", SamplerCatalog.resSamplers),
                                       after: "kl_optimal", SamplerCatalog.resSchedulers + [MiniMaxH3Model.nativeScheduler]),
          let defsJSON = parseJSON(Data(defsText.utf8)) as? JSON
    else {
        log("Missing comfy-core-nodes.json. Standard ComfyUI nodes are unavailable.")
        return []
    }

    let unets = env.unetFiles()
    // language model folders (Qwen4 / Qwen3.8 / Qwen3.5) appear as one entry, not as their shards
    let llmDirs = Set(llmFolders.values.map(\.rel))
    let teFiles = env.files(below: env.textEncodersDir, extensions: ["safetensors", "gguf"])
        .filter { f in !llmDirs.contains { f.hasPrefix($0 + "/") } } + llmFolders.keys.sorted()
    let vaes = env.files(below: env.vaeDir, extensions: ["safetensors", "gguf", "pt"])
    let ckpts = env.sdxlCheckpoints()

    let rawEntries = topLevelRawEntries(defsText)

    /// The ComfyUI definition with a file list put into one combo input.
    func info(_ name: String, files: [String: [String]] = [:]) -> JSON? {
        guard var d = defsJSON[name] as? JSON else { return nil }
        for (input, list) in files {
            if var input0 = d["input"] as? JSON, var req = input0["required"] as? JSON, var spec = req[input] as? [Any] {
                spec[0] = list
                req[input] = spec
                input0["required"] = req
                d["input"] = input0
            }
        }
        return d
    }

    /// Raw JSON text of the definition (key order kept), with the file lists filled in.
    func raw(_ name: String, files: [String: [String]]) -> String? {
        guard var text = rawEntries[name] else { return nil }
        for (input, list) in files {
            text = text.replacingOccurrences(of: "\"@@FILES:\(input)@@\"", with: String(decoding: jsonData(list), as: UTF8.self))
        }
        return text
    }

    var defs: [NodeDef] = []
    func add(_ name: String, files: [String: [String]] = [:], required: [String], outputNode: Bool = false,
             lazy: (input: String, skip: (Any?) -> Set<String>)? = nil,
             run: @escaping (_ inputs: [String: Any], _ ctx: NodeContext) throws -> NodeResult) {
        guard let i = info(name, files: files) else { return }
        var d = NodeDef(name: name, displayName: i["display_name"] as? String ?? name, category: i["category"] as? String ?? "",
                        pythonModule: i["python_module"] as? String ?? "nodes",
                        required: required.map { ($0, ["*"]) },
                        outputs: i["output"] as? [String] ?? [], outputNames: i["output_name"] as? [String] ?? [],
                        outputNode: outputNode, looseCombos: Set(required), run: run)
        d.lazyOn = lazy
        d.modelChoices = files
        d.infoOverride = i
        d.infoRaw = raw(name, files: files)
        defs.append(d)
    }

    // MARK: Loaders
    add("CheckpointLoaderSimple", files: ["ckpt_name": ckpts], required: ["ckpt_name"]) { inputs, _ in
        let v = try loadSelection(stringInput(inputs, "ckpt_name") ?? "")
        return NodeResult(outputs: v)
    }
    add("UNETLoader", files: ["unet_name": unets], required: ["unet_name", "weight_dtype"]) { inputs, _ in
        let m = try env.loadUNet(stringInput(inputs, "unet_name") ?? "")
        currentPolicy = m.policy
        return NodeResult(outputs: [.flow(FlowRef(model: m))])
    }
    add("CLIPLoader", files: ["clip_name": teFiles], required: ["clip_name", "type"]) { inputs, _ in
        let te = try env.loadTextEncoder(stringInput(inputs, "clip_name") ?? "", type: stringInput(inputs, "type") ?? "")
        return NodeResult(outputs: [.flowClip(te)])
    }
    add("VAELoader", files: ["vae_name": vaes], required: ["vae_name"]) { inputs, _ in
        NodeResult(outputs: [.flowVAE(try env.loadFlowVAE(stringInput(inputs, "vae_name") ?? ""))])
    }

    // MARK: Conditioning
    add("CLIPTextEncode", required: ["text", "clip"]) { inputs, _ in
        let text = stringInput(inputs, "text") ?? ""
        if let te = flowClipInput(inputs, "clip") { return NodeResult(outputs: [try flowEncode(te, text)]) }
        let clip = try modelInput(inputs, "clip")
        try clip.model.applyLoRAs(unet: nil, clip: clip.clipLoRAs)
        return NodeResult(outputs: [.conditioning(try clip.model.encode(text, clipLayer: clip.clipLayer))])
    }
    add("ConditioningZeroOut", required: ["conditioning"]) { inputs, _ in
        switch inputs["conditioning"] as? Value {
        case .flowConditioning(let c, let f, let r, let info)?: return NodeResult(outputs: [.flowConditioning(zeros(like: c), family: f, refs: r, info: info.map { FlowPromptInfo(slots: $0.slots, moss: $0.moss) })])
        case .conditioning(let c)?:
            var z = SDXLConditioning(context: zeros(like: c.context), pooled: zeros(like: c.pooled), text: "")
            z.controls = c.controls
            return NodeResult(outputs: [.conditioning(z)])
        default: throw NodeError("Missing conditioning")
        }
    }
    add("TextEncodeQwenImage21", required: ["clip", "prompt", "negative_prompt", "resolution"]) { inputs, ctx in
        guard let te = flowClipInput(inputs, "clip"), te.family == "qwen21" else {
            throw NodeError("Connect the Qwen Image 2.1 text encoder to clip (CLIPLoader type qwen_image).")
        }
        if let edit = try qwen21EditConditioning(te, inputs, ctx) { return edit }
        let pos = try flowEncode(te, stringInput(inputs, "prompt") ?? "")
        let neg: Value = ctx.usedOutputs.contains(1) ? try flowEncode(te, stringInput(inputs, "negative_prompt") ?? "") : pos
        let r = max(256, asInt(inputs["resolution"]) ?? 1024)
        return NodeResult(outputs: [pos, neg, .latent(.empty(width: r / 16 * 16, height: r / 16 * 16, batch: 1))])
    }
    add("SDMLXTextGenerateQwen21", required: ["clip", "prompt", "max_length", "sampling_mode"]) { inputs, ctx in try textGenerate(inputs, ctx) }
    add("TextGenerateV2", required: ["clip", "prompt", "max_length", "sampling_mode"]) { inputs, ctx in
        try textGenerate(inputs, ctx)
    }

    // MARK: Model options
    for name in ["ModelSamplingAuraFlow", "ModelSamplingSD3"] {
        add(name, required: ["model", "shift"]) { inputs, _ in
            guard var ref = flowInput(inputs, "model") else { throw NodeError("\(name) currently supports MOSS, Qwen 2.1 and Z-Image.") }
            ref.guidance.shift = asDouble(inputs["shift"]) ?? 3
            ref.guidance.fluxShift = nil
            return NodeResult(outputs: [.flow(ref)])
        }
    }
    add("ModelSamplingFlux", required: ["model", "max_shift", "base_shift", "width", "height"]) { inputs, _ in
        guard var ref = flowInput(inputs, "model") else { throw NodeError("ModelSamplingFlux requires a flow model.") }
        // ComfyUI: mu linear in the token count (256 -> base_shift, 4096 -> max_shift)
        let maxShift = asDouble(inputs["max_shift"]) ?? 1.15, baseShift = asDouble(inputs["base_shift"]) ?? 0.5
        let w = Double(asInt(inputs["width"]) ?? 1024), h = Double(asInt(inputs["height"]) ?? 1024)
        let m = (maxShift - baseShift) / (4096 - 256)
        let mu = (w * h / (8 * 8 * 2 * 2)) * m + (baseShift - m * 256)
        ref.guidance.fluxShift = exp(mu)
        ref.guidance.shift = nil
        return NodeResult(outputs: [.flow(ref)])
    }
    add("SkipLayerGuidanceDiTSimple", required: ["model", "double_layers", "single_layers", "start_percent", "end_percent"]) { inputs, _ in
        guard var ref = flowInput(inputs, "model") else { throw NodeError("Skip Layer Guidance currently supports MOSS, Qwen 2.1 and Z-Image.") }
        let text = (stringInput(inputs, "double_layers") ?? "") + "," + (stringInput(inputs, "single_layers") ?? "")
        ref.guidance.skipLayers = Set(text.split(whereSeparator: { !$0.isNumber }).compactMap { Int($0) })
        ref.guidance.skipStartPercent = asDouble(inputs["start_percent"]) ?? 0.01
        ref.guidance.skipEndPercent = asDouble(inputs["end_percent"]) ?? 0.15
        return NodeResult(outputs: [.flow(ref)])
    }
    add("QwenImage21Cache", required: ["model"]) { inputs, _ in
        NodeResult(outputs: [inputs["model"] as? Value])  // a PyTorch prefix cache; nothing to do here
    }
    add("LoraLoaderModelOnly", files: ["lora_name": loras], required: ["model", "lora_name", "strength_model"]) { inputs, _ in
        if let r = flowLoRAResult(inputs, try loraSpec(env, stringInput(inputs, "lora_name") ?? "", asDouble(inputs["strength_model"]) ?? 1).map { [$0] } ?? [], clipKey: nil) {
            return r
        }
        let model = try modelInput(inputs, "model")
        let specs = try loraSpec(env, stringInput(inputs, "lora_name") ?? "", asDouble(inputs["strength_model"]) ?? 1).map { [$0] } ?? []
        var m = model
        m.unetLoRAs += specs
        return NodeResult(outputs: [.model(m)])
    }
    add("LoraLoader", files: ["lora_name": loras], required: ["model", "clip", "lora_name", "strength_model", "strength_clip"]) { inputs, _ in
        if var r = flowLoRAResult(inputs, try loraSpec(env, stringInput(inputs, "lora_name") ?? "", asDouble(inputs["strength_model"]) ?? 1).map { [$0] } ?? [], clipKey: "clip") {
            // Flow text encoder: the clip LoRA travels with it (read by the Ideogram 4.6 magic prompt)
            if case .flowClip(let c)? = inputs["clip"] as? Value,
               let spec = try loraSpec(env, stringInput(inputs, "lora_name") ?? "", asDouble(inputs["strength_clip"]) ?? 1) {
                let lc = c as? FlowClipLoRA
                r.outputs[1] = .flowClip(FlowClipLoRA(base: lc?.base ?? c, loras: (lc?.loras ?? []) + [spec]))
            }
            return r
        }
        var m = try modelInput(inputs, "model")
        var c = try modelInput(inputs, "clip")
        let name = stringInput(inputs, "lora_name") ?? ""
        if let s = try loraSpec(env, name, asDouble(inputs["strength_model"]) ?? 1) { m.unetLoRAs.append(s) }
        if let s = try loraSpec(env, name, asDouble(inputs["strength_clip"]) ?? 1) { c.clipLoRAs.append(s) }
        return NodeResult(outputs: [.model(m), .model(c)])
    }

    // MARK: ControlNet
    add("ControlNetLoader", files: ["control_net_name": env.controlNetFiles()], required: ["control_net_name"]) { inputs, _ in
        NodeResult(outputs: [.controlNet(try env.loadControlNet(stringInput(inputs, "control_net_name") ?? ""), types: [])])
    }
    add("SetUnionControlNetType", required: ["control_net", "type"]) { inputs, _ in
        guard case .controlNet(let net, _)? = inputs["control_net"] as? Value else { throw NodeError("Connect the control_net input.") }
        let names = ["openpose", "depth", "hed/pidi/scribble/ted", "canny/lineart/anime_lineart/mlsd", "normal", "segment", "tile", "repaint"]
        let type = names.firstIndex(of: stringInput(inputs, "type") ?? "auto")
        if let type, net.isUnion, type >= net.typeCount { throw NodeError("\(net.url.lastPathComponent) does not support type \(names[type]). Use Union ProMax.") }
        return NodeResult(outputs: [.controlNet(net, types: type.map { [$0] } ?? [])])
    }
    add("ControlNetApplyAdvanced", required: ["positive", "negative", "control_net", "image", "strength", "start_percent", "end_percent"]) { inputs, _ in
        guard case .controlNet(let net, let types)? = inputs["control_net"] as? Value, case .images(let image)? = inputs["image"] as? Value else {
            throw NodeError("Apply ControlNet requires both control_net and image.")
        }
        let strength = asDouble(inputs["strength"]) ?? 1
        if strength == 0 { return NodeResult(outputs: [inputs["positive"] as? Value, inputs["negative"] as? Value]) }
        let control = SDXLControl(net: net, image: image, types: types,
                                  timing: .init(strength: strength, start: asDouble(inputs["start_percent"]) ?? 0, end: asDouble(inputs["end_percent"]) ?? 1, bySigma: true),
                                  fit: .cropCenter, nearest: true)
        return NodeResult(outputs: [try addControl(control, inputs["positive"]), try addControl(control, inputs["negative"])])
    }

    // MARK: Latents and sampling
    for name in ["EmptySD3LatentImage", "EmptyFlux2LatentImage"] {
        add(name, required: ["width", "height", "batch_size"]) { inputs, _ in
            let w = (asInt(inputs["width"]) ?? 1024) / 16 * 16, h = (asInt(inputs["height"]) ?? 1024) / 16 * 16
            let b = max(1, min(64, asInt(inputs["batch_size"]) ?? 1))
            return NodeResult(outputs: [.latent(.empty(width: max(64, w), height: max(64, h), batch: b))])
        }
    }
    add("KSampler", required: ["model", "seed", "steps", "cfg", "sampler_name", "scheduler", "positive", "negative", "latent_image", "denoise"]) { inputs, ctx in
        if let ref = flowInput(inputs, "model") { return try flowSample(ref, inputs, ctx) }
        let ref = try modelInput(inputs, "model")
        guard case .conditioning(let pos)? = inputs["positive"] as? Value, case .conditioning(let neg)? = inputs["negative"] as? Value,
              case .latent(let latent)? = inputs["latent_image"] as? Value
        else { throw NodeError("Connect all required KSampler inputs.") }
        var o = SampleOptions()
        o.steps = asInt(inputs["steps"]) ?? 20
        o.cfg = Float(asDouble(inputs["cfg"]) ?? 7)
        o.seed = asUInt64(inputs["seed"]) ?? 0
        o.sampler = stringInput(inputs, "sampler_name") ?? "euler"
        o.scheduler = stringInput(inputs, "scheduler") ?? "normal"
        o.denoise = asDouble(inputs["denoise"]) ?? 1
        o.differential = ref.differential
        o.ipAdapters = ref.ipAdapters
        try ref.model.applyLoRAs(unet: ref.unetLoRAs, clip: nil)
        let t0 = Date()
        let out = try ref.model.sample(positive: pos, negative: neg, latent: latent, options: o, progress: ctx.progress,
                                       preview: livePreview(inputs, ctx, space: "sdxl", own: ctx.extraData["preview_method"] != nil))
        log(String(format: "  Sampling %@/%@ %d steps: %.2f s, peak %@", o.sampler, o.scheduler, o.steps,
                   Date().timeIntervalSince(t0), gbString(peakMonitor.take())))
        return NodeResult(outputs: [.latent(out)])
    }
    add("DifferentialDiffusion", required: ["model"]) { inputs, _ in
        NodeResult(outputs: [try differentialDiffusion(inputs["model"] as? Value, strength: asDouble(inputs["strength"]) ?? 1, enabled: true)])
    }
    add("ReferenceLatent", required: ["conditioning"]) { inputs, _ in
        guard case .flowConditioning(let c, let f, var refs, let info)? = inputs["conditioning"] as? Value else {
            throw NodeError("Reference Latent needs conditioning from a compatible image model such as FLUX.2 or FLUX 3.")
        }
        if case .flowLatent(let l, let lf, _)? = inputs["latent"] as? Value {
            guard flowLatentSpace(lf) == flowLatentSpace(f) else { throw NodeError("The reference latent comes from a different model family (\(lf)).") }
            refs.append(l)
        }
        // MOSS: references that only see each other, unless the edit node chose another layout
        var moss = info?.moss
        if f == "moss-image", !refs.isEmpty {
            if moss == nil { moss = MossConditioning() }
            if moss!.references == nil { moss!.references = .isolated }
        }
        return NodeResult(outputs: [.flowConditioning(c, family: f, refs: refs, info: moss.map { FlowPromptInfo(moss: $0) })])
    }
    add("ModelPatchLoader", files: ["name": env.modelPatchFiles()], required: ["name"]) { inputs, _ in
        NodeResult(outputs: [.modelPatch(try env.loadModelPatch(stringInput(inputs, "name") ?? ""))])
    }
    add("ZImageFunControlnet", required: ["model", "model_patch", "vae", "strength"]) { inputs, _ in try applyFunControl(inputs) }
    add("MOSSImageControl", required: ["positive", "negative", "vae"]) { inputs, _ in try mossImageControl(inputs) }
    add("TextEncodeMOSSImageEdit", required: ["clip", "prompt", "edit_format"]) { inputs, _ in try mossImageEdit(inputs) }
    add("KSamplerAdvanced", required: ["model", "add_noise", "noise_seed", "steps", "cfg", "sampler_name", "scheduler", "positive", "negative",
                                       "latent_image", "start_at_step", "end_at_step", "return_with_leftover_noise"]) { inputs, ctx in
        try ksamplerAdvanced(inputs, ctx, modelKey: "model")
    }
    add("VAEDecode", required: ["samples", "vae"]) { inputs, _ in
        if case .flowLatent? = inputs["samples"] as? Value {
            return NodeResult(outputs: [.images(try flowDecode(inputs["samples"], vae: inputs["vae"]))])
        }
        guard case .latent(let l)? = inputs["samples"] as? Value else { throw NodeError("Missing samples") }
        let vae = try modelInput(inputs, "vae")
        return NodeResult(outputs: [.images(vae.model.decode(l))])
    }
    add("VAEEncode", required: ["pixels", "vae"]) { inputs, _ in
        guard case .images(let img)? = inputs["pixels"] as? Value else { throw NodeError("Missing pixels") }
        if let (z, family) = try flowEncode(img, vae: inputs["vae"]) { return NodeResult(outputs: [.flowLatent(z, family: family)]) }
        let vae = try modelInput(inputs, "vae")
        return NodeResult(outputs: [.latent(vae.model.encodeImages(img))])
    }

    add("SetLatentNoiseMask", required: ["samples", "mask"]) { inputs, _ in
        guard case .mask(let m)? = inputs["mask"] as? Value else { throw NodeError("Missing mask") }
        switch inputs["samples"] as? Value {
        case .flowLatent(let l, let f, _)?: return NodeResult(outputs: [.flowLatent(l, family: f, mask: m)])
        case .latent(var l)?:
            let mm = MaskOps.fit(m, width: l.width, height: l.height)
            l.noiseMask = MaskOps.bilinear(mm, height: l.height / 8, width: l.width / 8).expandedDimensions(axis: -1)
            return NodeResult(outputs: [.latent(l)])
        default: throw NodeError("Missing samples")
        }
    }
    add("VAEEncodeForInpaint", required: ["pixels", "vae", "mask", "grow_mask_by"]) { inputs, _ in
        guard case .images(let img)? = inputs["pixels"] as? Value, case .mask(let rawMask)? = inputs["mask"] as? Value else {
            throw NodeError("Both pixels and mask are required.")
        }
        // ComfyUI: masked pixels become neutral grey before encoding; the noise mask is grown by grow_mask_by
        let m = MaskOps.fit(rawMask, width: img.width, height: img.height)
        let keep = (1 - (m .> 0.5).asType(.float32)).expandedDimensions(axis: -1)
        let grey = (img.pixels.asType(.float32) - 127.5) * keep + 127.5
        let prepared = SDXLImages(pixels: clip(grey, min: 0, max: 255).round().asType(.uint8))
        let grown = MaskOps.grow(m, by: max(0, asInt(inputs["grow_mask_by"]) ?? 6))
        guard let (z, family) = try flowEncode(prepared, vae: inputs["vae"]) else {
            throw NodeError("VAE Encode (for Inpainting) supports MOSS, Qwen 2.1, Krea 2 and Z-Image. For SDXL use SDMLX Inpaint Conditioning.")
        }
        return NodeResult(outputs: [.flowLatent(z, family: family, mask: grown)])
    }

    // MARK: Custom sampling (flow families)
    add("RandomNoise", required: ["noise_seed"]) { inputs, _ in NodeResult(outputs: [.int(asInt(inputs["noise_seed"]) ?? 0)]) }
    add("DisableNoise", required: []) { _, _ in NodeResult(outputs: [.int(-1)]) }
    add("KSamplerSelect", required: ["sampler_name"]) { inputs, _ in NodeResult(outputs: [.string(stringInput(inputs, "sampler_name") ?? "euler")]) }
    defs.append(NodeDef(
        name: "ManualSigmas", displayName: "Manual Sigmas", category: "model/sampling/sigmas",
        pythonModule: "comfy_extras.nodes_custom_sampler",
        description: "Enter noise levels in descending order. Each pair of consecutive values defines one step.",
        required: [("sigmas", ["STRING", ["default": "1, 0.5, 0", "multiline": true,
                                          "tooltip": "Separate with commas or spaces. Use a decimal point. End with 0 for a complete pass."]])],
        outputs: ["SIGMAS"], outputNames: ["SIGMAS"],
        run: { inputs, _ in
            let values = try parseManualSigmas(stringInput(inputs, "sigmas") ?? "")
            return NodeResult(outputs: [.sigmas(values)])
        }))
    add("Flux2Scheduler", required: ["steps", "width", "height"]) { inputs, _ in
        NodeResult(outputs: [.sigmas(flux2Sigmas(steps: asInt(inputs["steps"]) ?? 20, width: asInt(inputs["width"]) ?? 1024,
                                                 height: asInt(inputs["height"]) ?? 1024))])
    }
    add("BasicScheduler", required: ["model", "scheduler", "steps", "denoise"]) { inputs, _ in
        guard let ref = flowInput(inputs, "model") else { throw NodeError("BasicScheduler supports flow models (MOSS, Qwen 2.1, Z-Image, FLUX.2).") }
        let steps = max(1, asInt(inputs["steps"]) ?? 20), denoise = asDouble(inputs["denoise"]) ?? 1
        do {
            var s = try ref.guidance.sigmas(ref.model, stringInput(inputs, "scheduler") ?? "simple", steps: denoise < 0.9999 ? Int(Double(steps) / denoise) : steps)
            if denoise < 0.9999 { s = Array(s.suffix(steps + 1)) }
            return NodeResult(outputs: [.sigmas(s)])
        } catch let e as SDXLError { throw NodeError(e.localizedDescription) }
    }
    add("CFGGuider", required: ["model", "positive", "negative", "cfg"]) { inputs, _ in
        guard let ref = flowInput(inputs, "model") else { throw NodeError("CFGGuider requires a flow model.") }
        return NodeResult(outputs: [.guider(ref, positive: inputs["positive"] as? Value, negative: inputs["negative"] as? Value,
                                            cfg: asDouble(inputs["cfg"]) ?? 8)])
    }
    add("BasicGuider", required: ["model", "conditioning"]) { inputs, _ in
        guard let ref = flowInput(inputs, "model") else { throw NodeError("BasicGuider requires a flow model.") }
        return NodeResult(outputs: [.guider(ref, positive: inputs["conditioning"] as? Value, negative: nil, cfg: 1)])
    }
    add("SamplerCustomAdvanced", required: ["noise", "guider", "sampler", "sigmas", "latent_image"]) { inputs, ctx in
        guard case .guider(let ref, let pos, let neg, let cfg)? = inputs["guider"] as? Value else { throw NodeError("Missing guider") }
        guard case .sigmas(let sig)? = inputs["sigmas"] as? Value else { throw NodeError("Missing sigmas") }
        let seed = asInt(inputs["noise"]) ?? 0
        var sub: [String: Any] = ["latent_image": inputs["latent_image"] as Any, "cfg": cfg, "sampler_name": stringInput(inputs, "sampler") ?? "euler",
                                  "seed": seed < 0 ? 0 : seed, "__sigmas": Value.sigmas(sig), "__add_noise": seed >= 0 ? 1 : 0]
        if let pos { sub["positive"] = pos }
        if let neg { sub["negative"] = neg }
        let r = try flowSample(ref, sub, ctx)
        return NodeResult(outputs: [r.outputs[0], r.outputs[0]])
    }

    // MARK: Utilities
    add("ResolutionSelector", required: ["aspect_ratio", "megapixels", "multiple"]) { inputs, _ in
        let ratios: [String: (Double, Double)] = [
            "1:1 (Square)": (1, 1), "2:3 (Portrait Photo)": (2, 3), "3:2 (Photo)": (3, 2), "3:4 (Portrait Standard)": (3, 4),
            "4:3 (Standard)": (4, 3), "9:16 (Portrait Widescreen)": (9, 16), "16:9 (Widescreen)": (16, 9), "21:9 (Ultrawide)": (21, 9),
        ]
        let (rw, rh) = ratios[stringInput(inputs, "aspect_ratio") ?? ""] ?? (1, 1)
        let mp = asDouble(inputs["megapixels"]) ?? 1, multiple = Double(max(1, asInt(inputs["multiple"]) ?? 8))
        let scale = (mp * 1024 * 1024 / (rw * rh)).squareRoot()
        // Python round(): ties to even
        let w = Int((rw * scale / multiple).rounded(.toNearestOrEven) * multiple)
        let h = Int((rh * scale / multiple).rounded(.toNearestOrEven) * multiple)
        return NodeResult(outputs: [.int(w), .int(h)])
    }
    add("SaveImageAdvanced", required: ["images", "filename_prefix"], outputNode: true) { inputs, ctx in
        guard case .images(let imgs)? = inputs["images"] as? Value else { throw NodeError("Missing images") }
        if let f = stringInput(inputs, "format"), f != "png" { log("  Unsupported format \(f). Saving as PNG.") }
        let saved = try env.save(imgs, prefix: stringInput(inputs, "filename_prefix") ?? "ComfyUI", kind: "output", ctx: ctx)
        return NodeResult(outputs: [.images(imgs)], ui: ["images": saved])
    }
    add("ComfySwitchNode", required: ["switch"], lazy: (input: "switch", skip: { v in asBool(v) == true ? ["on_false"] : ["on_true"] })) { inputs, _ in
        let key = asBool(inputs["switch"]) == true ? "on_true" : "on_false"
        guard let v = inputs[key] else { throw NodeError("Switch: connect input \(key).") }
        return NodeResult(outputs: [v as? Value ?? .string("\(v)")])
    }
    // Crystools / KJNodes switches: the unused branch is lazy and never evaluated
    func anyValue(_ v: Any?) -> Value? {
        if let v = v as? Value { return v }
        if let s = v as? String { return .string(s) }
        if let n = v as? NSNumber { return CFNumberIsFloatType(n) ? .float(n.doubleValue) : .int(n.intValue) }
        return nil
    }
    func boolSwitch(_ name: String, decider: String) {
        add(name, required: [decider], lazy: (input: decider, skip: { v in asBool(v) ?? true ? ["on_false"] : ["on_true"] })) { inputs, _ in
            let key = asBool(inputs[decider]) ?? true ? "on_true" : "on_false"
            guard let v = anyValue(inputs[key]) else { throw NodeError("\(name): connect input \(key).") }
            return NodeResult(outputs: [v])
        }
    }
    for kind in ["any", "latent", "conditioning", "image", "mask", "string"] { boolSwitch("Switch \(kind) [Crystools]", decider: "boolean") }
    boolSwitch("LazySwitchKJ", decider: "switch")
    add("Switch from any [Crystools]", required: ["any", "boolean"]) { inputs, _ in
        let v = anyValue(inputs["any"])
        return NodeResult(outputs: asBool(inputs["boolean"]) ?? true ? [v, nil] : [nil, v])
    }
    // Easy-Use index switches: only value<index> is evaluated
    for (name, prefix) in [("easy anythingIndexSwitch", "value"), ("easy imageIndexSwitch", "image"),
                           ("easy textIndexSwitch", "text"), ("easy conditioningIndexSwitch", "cond")] {
        add(name, required: ["index"], lazy: (input: "index", skip: { v in
            let i = asInt(v) ?? 0
            return Set((0 ..< 20).filter { $0 != i }.map { "\(prefix)\($0)" })
        })) { inputs, _ in
            let key = "\(prefix)\(asInt(inputs["index"]) ?? 0)"
            guard let v = anyValue(inputs[key]) else { throw NodeError("\(name): connect input \(key).") }
            return NodeResult(outputs: [v])
        }
    }
    add("easy imageSwitch", required: ["image_a", "image_b", "boolean"],
        lazy: (input: "boolean", skip: { v in asBool(v) == true ? ["image_b"] : ["image_a"] })) { inputs, _ in
        let key = asBool(inputs["boolean"]) == true ? "image_a" : "image_b"
        guard let v = anyValue(inputs[key]) else { throw NodeError("easy imageSwitch: connect input \(key).") }
        return NodeResult(outputs: [v])
    }
    add("easy textSwitch", required: ["input"],
        lazy: (input: "input", skip: { v in asInt(v) == 1 ? ["text2"] : ["text1"] })) { inputs, _ in
        NodeResult(outputs: [anyValue(inputs[asInt(inputs["input"]) == 1 ? "text1" : "text2"])])
    }
    add("PreviewAny", required: ["source"], outputNode: true) { inputs, _ in
        var text = ""
        switch inputs["source"] {
        case let v as Value:
            switch v {
            case .string(let s): text = s
            case .int(let i): text = String(i)
            case .float(let d): text = String(d)
            case .data(let d): text = String(decoding: jsonData(d), as: UTF8.self)
            default: text = "\(v)"
            }
        case let s as String: text = s
        case let other?: text = "\(other)"
        case nil: break
        }
        return NodeResult(outputs: [.string(text)], ui: ["text": [text]])
    }
    add("StringConcatenate", required: ["string_a", "string_b", "delimiter"]) { inputs, _ in
        NodeResult(outputs: [.string((stringInput(inputs, "string_a") ?? "") + (stringInput(inputs, "delimiter") ?? "") + (stringInput(inputs, "string_b") ?? ""))])
    }
    add("StringReplace", required: ["string", "find", "replace"]) { inputs, _ in
        NodeResult(outputs: [.string((stringInput(inputs, "string") ?? "").replacingOccurrences(of: stringInput(inputs, "find") ?? "", with: stringInput(inputs, "replace") ?? ""))])
    }
    add("StringTrim", required: ["string", "mode"]) { inputs, _ in
        let s = stringInput(inputs, "string") ?? ""
        let out: String
        switch stringInput(inputs, "mode") ?? "Both" {
        case "Left": out = String(s.drop(while: { $0.isWhitespace }))
        case "Right": out = String(s.reversed().drop(while: { $0.isWhitespace }).reversed())
        default: out = s.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return NodeResult(outputs: [.string(out)])
    }
    add("ImageScaleToTotalPixels", required: ["image", "upscale_method", "megapixels"]) { inputs, _ in
        guard case .images(let imgs)? = inputs["image"] as? Value else { throw NodeError("Missing image") }
        return NodeResult(outputs: [.images(scaleToMegapixels(imgs, asDouble(inputs["megapixels"]) ?? 1, steps: asInt(inputs["resolution_steps"]) ?? 1,
                                                                      method: stringInput(inputs, "upscale_method") ?? "lanczos"))])
    }
    add("GetImageSize", required: ["image"]) { inputs, _ in
        guard case .images(let imgs)? = inputs["image"] as? Value else { throw NodeError("Missing image") }
        return NodeResult(outputs: [.int(imgs.width), .int(imgs.height), .int(imgs.count)])
    }
    for name in ["PrimitiveString", "PrimitiveStringMultiline"] {
        add(name, required: ["value"]) { inputs, _ in NodeResult(outputs: [.string(stringInput(inputs, "value") ?? "")]) }
    }
    add("PrimitiveInt", required: ["value"]) { inputs, _ in NodeResult(outputs: [.int(asInt(inputs["value"]) ?? 0)]) }
    add("PrimitiveFloat", required: ["value"]) { inputs, _ in NodeResult(outputs: [.float(asDouble(inputs["value"]) ?? 0)]) }
    add("PrimitiveBoolean", required: ["value"]) { inputs, _ in NodeResult(outputs: [inputs["value"] as? Value ?? .int(asBool(inputs["value"]) == true ? 1 : 0)]) }
    boundingBoxNodes(env: env) { name, required, outputNode, run in add(name, required: required, outputNode: outputNode, run: run) }
    utilityNodes(env: env) { name, required, outputNode, run in add(name, required: required, outputNode: outputNode, run: run) }
    colorMatchNodes { name, required, outputNode, run in add(name, required: required, outputNode: outputNode, run: run) }
    miniMaxH3Nodes(env: env) { name, required, outputNode, run in add(name, required: required, outputNode: outputNode, run: run) }
    ideogram4Nodes(env: env) { name, required, outputNode, run in add(name, required: required, outputNode: outputNode, run: run) }
    let loraStackFiles = Dictionary(uniqueKeysWithValues: (1 ... 4).map { (String(format: "lora_%02d", $0), ["None"] + env.loras()) })
    rgthreeNodes(env: env) { name, required, outputNode, run in
        add(name, files: name == "Lora Loader Stack (rgthree)" ? loraStackFiles : [:], required: required, outputNode: outputNode, run: run)
    }
    return defs
}

func zeros(like a: MLXArray) -> MLXArray { MLXArray.zeros(a.shape, dtype: a.dtype) }

/// ComfyUI KSamplerAdvanced (also SDMLX KSampler Advanced): the full curve for `steps`, cut to start/end; without
/// leftover noise the last sigma of a cut curve becomes 0.
func advancedSigmas<T: BinaryFloatingPoint>(_ full: [T], _ inputs: [String: Any]) -> [T] {
    let steps = full.count - 1
    let start = max(0, asInt(inputs["start_at_step"]) ?? 0), end = min(steps, asInt(inputs["end_at_step"]) ?? 10000)
    guard start < end else { return [] }
    var s = Array(full[start ... end])
    if end < steps, (stringInput(inputs, "return_with_leftover_noise") ?? "disable") != "enable" { s[s.count - 1] = 0 }
    return s
}

/// ComfyUI / SDMLX Differential Diffusion: marks the model; the samplers apply it to latents with a noise mask.
func differentialDiffusion(_ model: Value?, strength: Double, enabled: Bool) throws -> Value {
    let s = enabled ? max(0, min(1, strength)) : nil
    switch model {
    case .flow(var ref)?: ref.guidance.differential = s; return .flow(ref)
    case .model(var ref)?: ref.differential = s; return .model(ref)
    default: throw NodeError("Differential Diffusion requires a model.")
    }
}

/// comfy_extras/nodes_flux.py get_schedule: empirical mu from image tokens and steps (also diffusers/mflux FLUX.2)
func flux2Sigmas(steps stepsIn: Int, width: Int, height: Int) -> [Float] {
    let steps = max(1, stepsIn)
    let seq = (Double(width) * Double(height) / 256).rounded()
    let (a1, b1, a2, b2) = (8.73809524e-05, 1.89833333, 0.00016927, 0.45666666)
    var mu: Double
    if seq > 4300 { mu = a2 * seq + b2 } else {
        let m200 = a2 * seq + b2, m10 = a1 * seq + b1
        let a = (m200 - m10) / 190, b = m200 - 200 * a
        mu = a * Double(steps) + b
    }
    return (0 ... steps).map { i -> Float in
        let t = 1 - Double(i) / Double(steps)
        return t <= 0 ? 0 : Float(exp(mu) / (exp(mu) + (1 / t - 1)))
    }
}

/// ComfyUI ImageScaleToTotalPixels: sqrt(total / (w·h)) scaling, sides rounded to `steps`.
func scaleToMegapixels(_ imgs: SDXLImages, _ megapixels: Double, steps: Int, method: String) -> SDXLImages {
    let total = megapixels * 1024 * 1024, st = Double(max(1, steps))
    let f = (total / Double(imgs.width * imgs.height)).squareRoot()
    let w = Int((Double(imgs.width) * f / st).rounded(.toNearestOrEven) * st), h = Int((Double(imgs.height) * f / st).rounded(.toNearestOrEven) * st)
    return resized(imgs, width: max(1, w), height: max(1, h), method: method)
}

func ksamplerAdvanced(_ inputs: [String: Any], _ ctx: NodeContext, modelKey: String) throws -> NodeResult {
    let addNoise: Bool = {
        if let s = stringInput(inputs, "add_noise") { return s != "disable" }
        return asBool(inputs["add_noise"]) ?? true
    }()
    let steps = max(1, asInt(inputs["steps"]) ?? 20)
    if let ref = flowInput(inputs, modelKey) {
        let full = try ref.guidance.kSamplerSigmas(ref.model, sampler: stringInput(inputs, "sampler_name") ?? "euler",
                                                  scheduler: stringInput(inputs, "scheduler") ?? ref.model.defaultScheduler, steps: steps)
        let sig = advancedSigmas(full, inputs)
        if sig.count < 2 {
            let l = inputs["latent_image"] as? Value
            return NodeResult(outputs: modelKey == "model" ? [l] : [nil, l])
        }
        var sub = inputs
        sub["seed"] = inputs["noise_seed"]
        sub["denoise"] = 1.0
        sub["__sigmas"] = Value.sigmas(sig)
        sub["__add_noise"] = addNoise ? 1 : 0
        let r = try flowSample(ref, sub, ctx)
        return modelKey == "model" ? NodeResult(outputs: [r.outputs.last ?? nil]) : r
    }
    let ref = try modelInput(inputs, modelKey)
    guard case .conditioning(let pos)? = inputs["positive"] as? Value, case .conditioning(let neg)? = inputs["negative"] as? Value,
          case .latent(let latent)? = inputs["latent_image"] as? Value
    else { throw NodeError("Connect all required KSampler inputs.") }
    var o = SampleOptions()
    o.steps = steps
    o.cfg = Float(asDouble(inputs["cfg"]) ?? 7)
    if asBool(inputs["force_no_cfg"]) == true { o.cfg = 1 }
    o.seed = asUInt64(inputs["noise_seed"]) ?? 0
    o.sampler = stringInput(inputs, "sampler_name") ?? "euler"
    o.scheduler = stringInput(inputs, "scheduler") ?? "normal"
    o.addNoise = addNoise
    o.differential = ref.differential
    o.ipAdapters = ref.ipAdapters
    do {
        o.sigmasOverride = advancedSigmas(try ref.model.sigmaCurve(o), inputs)
    } catch let e as SDXLError { throw NodeError(e.localizedDescription) }
    try ref.model.applyLoRAs(unet: ref.unetLoRAs, clip: nil)
    let t0 = Date()
    let out = try ref.model.sample(positive: pos, negative: neg, latent: latent, options: o, progress: ctx.progress,
                                   preview: livePreview(inputs, ctx, space: "sdxl", own: modelKey != "model" ? asBool(inputs["preview"]) == true : ctx.extraData["preview_method"] != nil))
    log(String(format: "  Sampling (advanced) %@/%@ steps %d–%d: %.2f s, peak %@", o.sampler, o.scheduler,
               asInt(inputs["start_at_step"]) ?? 0, min(steps, asInt(inputs["end_at_step"]) ?? steps),
               Date().timeIntervalSince(t0), gbString(peakMonitor.take())))
    if modelKey == "model" { return NodeResult(outputs: [.latent(out)]) }
    var images: Value?
    if ctx.usedOutputs.contains(0), let vae = try? modelInput(inputs, "mlx_vae") { images = .images(vae.model.decode(out)) }
    return NodeResult(outputs: [images, .latent(out)])
}

/// ComfyUI Generate Text and SDMLX Generate Prompt share the same generators.
func textGenerate(_ inputs: [String: Any], _ ctx: NodeContext) throws -> NodeResult {
    var gemmaGen: StandaloneTextEncoder?
    if case .ltxClip(let dir)? = inputs["clip"] as? Value {
        if Gemma4Text.isPackage(dir) { throw NodeError("Prompt generation requires the Gemma 3 CLIP from LTX-2.3. Gemma 4 is unsupported.") }
        gemmaGen = try ctx.env.loadGemmaGenerator(dir)
    }
    let encoder = gemmaGen ?? { () -> StandaloneTextEncoder? in
        if case .flowClip(let te)? = inputs["clip"] as? Value { return te as? StandaloneTextEncoder }
        return nil
    }()
    guard let encoder, let gen = encoder.generator else {
        let what: String
        switch inputs["clip"] as? Value {
        case nil: what = "Connect the clip input."
        case .flowClip(let te)?: what = "The connected CLIP (\(te.family)) cannot generate text. Choose a language model."
        default: what = "The connected CLIP cannot generate text. Choose a language model."
        }
        throw NodeError(what + " Choose a model in SDMLX LLM Loader (Vision for image captions) "
            + "or the text encoder for MOSS, Krea 2, FLUX.2 [klein] or Z-Image.")
    }
    if inputs["video"] != nil || inputs.keys.contains(where: { $0.hasPrefix("videos.") }) || inputs["audio"] != nil {
        throw NodeError("Prompt enhancement accepts text and images only. Remove video or audio inputs.")
    }
    // reference images: SDMLX "image" (a batch) or ComfyUI TextGenerateV2 "images.imageN"
    var images: [MLXArray] = []
    let imageKeys = ["image"] + inputs.keys.filter { $0.hasPrefix("images.") }.sorted()
    for key in imageKeys {
        guard case .images(let imgs)? = inputs[key] as? Value else { continue }
        for b in 0 ..< imgs.count { images.append(imgs.pixels[b].asType(.float32) / 255) }
    }
    if encoder.family == "gemma3" {
        // Comfy Gemma3 tokenizer: area resize to about 896² pixels, keeping the aspect ratio
        images = images.map { img in
            let h = img.dim(0), w = img.dim(1), s = (Double(896 * 896) / Double(w * h)).squareRoot()
            return resizeImage(img.expandedDimensions(axis: 0), width: Int((Double(w) * s).rounded(.toNearestOrEven)),
                               height: Int((Double(h) * s).rounded(.toNearestOrEven)), method: "area")[0]
        }
    }
    var s = TextSampling()
    // dynamic combo: "sampling_mode": "on"/"off" plus "sampling_mode.<name>" values
    s.doSample = (stringInput(inputs, "sampling_mode") ?? "on") == "on"
    func opt(_ n: String) -> Any? { inputs["sampling_mode." + n] ?? inputs[n] }
    if let v = asDouble(opt("temperature")) { s.temperature = Float(v) }
    if let v = asInt(opt("top_k")) { s.topK = v }
    if let v = asDouble(opt("top_p")) { s.topP = Float(v) }
    if let v = asDouble(opt("min_p")) { s.minP = Float(v) }
    if let v = asDouble(opt("repetition_penalty")) { s.repetitionPenalty = Float(v) }
    if let v = asDouble(opt("presence_penalty")) { s.presencePenalty = Float(v) }
    if let v = asUInt64(opt("seed")) { s.seed = v }
    let thinking = asBool(inputs["thinking"]) ?? false
    let template = asBool(inputs["use_default_template"]) ?? true
    let maxTokens = max(1, min(32768, asInt(inputs["max_length"]) ?? 512))
    // same model, text, images and settings (incl. seed) give the same text: reuse it instead of generating again
    var hasher = Hasher()
    for key in imageKeys { if case .images(let imgs)? = inputs[key] as? Value { hasher.combine(imgs.pixels.shape); hasher.combine(imgs.pixels.asArray(UInt8.self)) } }
    // Older workflows serialized the combo as a Boolean. A missing value
    // and legacy tree presets retain the previous automatic behavior.
    let mode = stringInput(inputs, "mtp") ?? asInt(inputs["mtp"]).map(String.init)
    switch mode {
    case "off", "false", "0": s.mtpDepth = 0
    case "2", "3", "4", "5": s.mtpDepth = Int(mode!)!
    case nil: s.mtpDepth = asBool(inputs["mtp"]) == false ? 0 : 1
    default: s.mtpDepth = 1
    }
    var vision: (seconds: Double, tokens: Int, total: Int)?
    var mtp: (depth: Int, accepted: Int, checked: Int)?
    s.onVision = { vision = ($0, $1, $2) }
    s.onMTP = { mtp = ($0, $1, $2) }
    let keep = asBool(inputs["keep_model_loaded"]) ?? false
    ctx.env.selectGenerator(encoder, keep: keep)
    let cacheKey = [encoder.cacheKey, stringInput(inputs, "prompt") ?? "", template ? (stringInput(inputs, "system_prompt") ?? "") : "",
                    "\(thinking)", "\(template)", "\(maxTokens)", "\(s.doSample)", "\(s.temperature)", "\(s.topK)", "\(s.topP)", "\(s.minP)",
                    "\(s.repetitionPenalty)", "\(s.presencePenalty)", "\(s.seed)", "\(s.mtpDepth)", "\(hasher.finalize())"].joined(separator: "\u{1F}")
    if !encoder.cacheKey.isEmpty, let hit = generatedTextCache.first(where: { $0.key == cacheKey }) {
        log("  Prompt enhancement unchanged. Reusing the previous result.")
        return hit.result
    }
    ctx.env.prepareGenerator(encoder)
    let before = Memory.activeMemory
    let t0 = ProcessInfo.processInfo.systemUptime
    var first: Double?, last: Double?
    var count = 0
    let raw = try gen(stringInput(inputs, "prompt") ?? "", template ? (stringInput(inputs, "system_prompt") ?? "") : "", thinking,
                      maxTokens, s, template, images) { i, total in
        let now = ProcessInfo.processInfo.systemUptime
        if first == nil { first = now }
        last = now
        count = i
        return ctx.progress(i, total)
    }
    let elapsed = ProcessInfo.processInfo.systemUptime - t0
    // MLX counts live weights separately from the reusable buffer cache.
    encoder.generatorBytes = max(encoder.generatorBytes, Memory.activeMemory - before, 1)
    ctx.env.selectGenerator(encoder, keep: keep)
    if let vision {
        log(String(format: "  Vision %.3f s · %d image tokens · %d input tokens", vision.seconds, vision.tokens, vision.total))
    }
    if let first, let last {
        let rate = count > 1 && last > first ? String(format: "%.2f tokens/s", Double(count - 1) / (last - first)) : "n/a"
        log(String(format: "  First token %.3f s · decode %.3f s · %@", first - t0, last - first, rate))
    }
    if let mtp {
        if mtp.depth == 0 {
            log(s.mtpDepth == 0 ? "  Qwen 4 MTP · off" : "  Qwen 4 MTP · inactive (unavailable or single token)")
        } else {
            let rate = mtp.checked > 0 ? String(format: "%.1f%%", 100 * Double(mtp.accepted) / Double(mtp.checked)) : "n/a"
            log("  Qwen 4 MTP · depth \(mtp.depth) · accepted \(mtp.accepted)/\(mtp.checked) (\(rate))")
        }
    }
    log(String(format: "  Prompt enhancement: %d Tokens in %.1f s", count, elapsed))
    // </think> ends reasoning; text before it is the thinking output
    var text = raw, reasoning = ""
    if let r = raw.range(of: "</think>") {
        reasoning = String(raw[..<r.lowerBound]).replacingOccurrences(of: "<think>", with: "")
        text = String(raw[r.upperBound...])
    }
    let result = NodeResult(outputs: [.string(text.trimmingCharacters(in: .whitespacesAndNewlines)),
                                      .string(reasoning.trimmingCharacters(in: .whitespacesAndNewlines))])
    generatedTextCache.removeAll { $0.key == cacheKey }
    generatedTextCache.append((cacheKey, result))
    if generatedTextCache.count > 16 { generatedTextCache.removeFirst() }
    return result
}

/// last generated prompts (ComfyUI would serve an unchanged node from its execution cache)
nonisolated(unsafe) var generatedTextCache: [(key: String, result: NodeResult)] = []

/// Splits a JSON object's text into its top-level members (name -> raw value text), keeping the text as is.
func topLevelRawEntries(_ text: String) -> [String: String] {
    let chars = Array(text.utf8)
    var i = 0, out: [String: String] = [:]
    func skipWS() { while i < chars.count, [9, 10, 13, 32].contains(chars[i]) { i += 1 } }
    func readString() -> String {
        // at opening quote
        let start = i
        i += 1
        while i < chars.count, chars[i] != 34 { if chars[i] == 92 { i += 1 }; i += 1 }
        i += 1
        return (try? JSONSerialization.jsonObject(with: Data(chars[start ..< i]), options: .fragmentsAllowed)) as? String ?? ""
    }
    func skipValue() {
        var depth = 0, inString = false
        while i < chars.count {
            let c = chars[i]
            if inString {
                if c == 92 { i += 1 } else if c == 34 { inString = false }
            } else if c == 34 { inString = true }
            else if c == 123 || c == 91 { depth += 1 }
            else if c == 125 || c == 93 { if depth == 0 { return }; depth -= 1; if depth == 0 { i += 1; return } }
            else if c == 44 && depth == 0 { return }
            i += 1
        }
    }
    skipWS(); guard i < chars.count, chars[i] == 123 else { return [:] }
    i += 1
    while i < chars.count {
        skipWS()
        if chars[i] == 125 { break }
        let key = readString()
        skipWS(); i += 1  // colon
        skipWS()
        let start = i
        skipValue()
        out[key] = String(decoding: chars[start ..< i], as: UTF8.self)
        skipWS()
        if i < chars.count, chars[i] == 44 { i += 1 }
    }
    return out
}

/// Encodes with a flow VAE (VAELoader or a flow model's own VAE); nil for SDXL VAEs.
func flowEncode(_ images: SDXLImages, vae: Any?) throws -> (MLXArray, String)? {
    let t0 = Date()
    var result: (MLXArray, String)?
    switch vae as? Value {
    case .flowVAE(let v)?: result = (try v.encodeImages(images), v.family)
    case .flow(let ref)?: result = (try ref.model.encodeImages(images), ref.model.family)
    default: return nil
    }
    log(String(format: "  VAE-Encode: %.2f s", Date().timeIntervalSince(t0)))
    return result
}

/// Keep the ComfyUI ManualSigmas class and input names for workflow interchange.
func parseManualSigmas(_ raw: String) throws -> [Float] {
    var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)[...]
    if text.first == "[", text.last == "]" { text = text.dropFirst().dropLast() }
    let parts = text.split { $0.isWhitespace || $0 == "," || $0 == ";" }
    guard parts.count >= 2 else { throw NodeError("Enter at least two sigma values, for example 1, 0.5, 0.") }
    var curve: [Float] = []
    for (index, part) in parts.enumerated() {
        guard let value = Float(part), value.isFinite, value >= 0 else {
            throw NodeError("Invalid sigma at position \(index + 1). Use nonnegative numbers with a decimal point.")
        }
        if let previous = curve.last, value >= previous {
            throw NodeError("Sigma values must decrease at each step. Check position \(index + 1).")
        }
        curve.append(value)
    }
    return curve
}
