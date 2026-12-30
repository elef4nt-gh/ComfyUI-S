// LTX-2.3 in the graph: SDMLX loader / CLIP loader (ltx2) / text encode / LTX2 Conditioning / LTX2 Sampler and the
// ComfyUI video nodes CreateVideo and SaveVideo.

import Foundation
import MLX
import SDXLEngine

extension Environment {
    /// LTX-2.3 packages below the SDMLX folder (split_model.json with model_version 2.3.x)
    func ltxPackages() -> [String] {
        var result: [String] = []
        for root in sdmlxRoots {
            guard let e = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else { continue }
            let base = root.standardizedFileURL.path + "/"
            for case let url as URL in e where url.pathExtension == "sdmlx" {
                e.skipDescendants()
                let rel = String(url.standardizedFileURL.path.dropFirst(base.count))
                if !result.contains(rel), LTX2Model.isPackage(url) { result.append(rel) }
            }
        }
        return result.sorted { $0.lowercased() < $1.lowercased() }
    }

    /// The catalog and the sampler must resolve the same complete split package.
    /// A cancelled download in an earlier root may leave the directory or manifest behind.
    func ltx23Package(_ rel: String) -> (url: URL, transformer: String)? {
        for base in sdmlxRoots {
            guard let root = safeChild(base, rel),
                  let data = try? Data(contentsOf: root.appending(path: "split_model.json")),
                  let j = parseJSON(data) as? JSON, (j["model_version"] as? String)?.hasPrefix("2.3") == true,
                  let files = try? FileManager.default.contentsOfDirectory(atPath: root.path).sorted() else { continue }
            // Use the same first matching component as LTX2Model.file.
            func component(_ prefix: String) -> String? {
                guard let name = files.first(where: { $0.hasPrefix(prefix) && $0.hasSuffix(".safetensors") }),
                      let attrs = try? root.appending(path: name).resolvingSymlinksInPath()
                        .resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                      attrs.isRegularFile == true, (attrs.fileSize ?? 0) > 8 else { return nil }
                return name
            }
            if let transformer = component("transformer"),
               ["connector", "vae_decoder", "vae_encoder", "audio_vae", "vocoder"].allSatisfy({ component($0) != nil }) {
                return (root, transformer)
            }
        }
        return nil
    }

    /// Keep support for other LTX package formats and standalone upscaler donors.
    func ltxPackageURL(_ rel: String) -> URL? {
        ltx23Package(rel)?.url ?? sdmlxPackageURL(rel)
    }

    /// Gemma 3 directory for an SDMLX CLIP loader name ("sdmlx/text_encoders/gemma-3-12b-it-4bit.sdmlx" or a bare name)
    func gemmaDir(_ name: String) throws -> URL {
        var rel = name.hasPrefix("sdmlx/") ? String(name.dropFirst(6)) : name
        // LTX-2.5 packages carry their Gemma 4 ("<package> [Gemma4 LTX-2.5 Lab]")
        if let r = rel.range(of: " [") { rel = String(rel[..<r.lowerBound]) }
        if let u = sdmlxPackageURL(rel), Gemma4Text.isPackage(u) { return u }
        for cand in [sdmlxPackageURL(rel), sdmlxPackageURL("text_encoders/" + rel), modelURL(textEncodersDir, rel)] {
            if let c = cand, FileManager.default.fileExists(atPath: c.appending(path: "tokenizer.json").path) { return c }
        }
        throw NodeError("Gemma 3 text encoder for LTX not found: \(name)")
    }
}

extension Environment {
    /// LTX-2.3 checkpoints (single ComfyUI files) in diffusion_models
    func ltxDiffusionModels() -> [String] {
        files(below: diffusionModelsDir, extensions: ["safetensors"]).filter { modelURL(diffusionModelsDir, $0).map(LTX2Checkpoint.isCheckpoint) ?? false }
    }

    /// Identify the actual scale from the header, including renamed files in
    /// subfolders. Prefer the latest LTX-2.3 release for each scale.
    func ltxLatentUpscalers() -> [LTX2Upsampler.Scale: URL] {
        let dir = modelsRoot.appending(path: "latent_upscale_models")
        func rank(_ url: URL) -> [Int] {
            let name = url.lastPathComponent.lowercased().replacingOccurrences(of: "_", with: "-")
            let official = name.contains("ltx-2.3") || name.contains("ltx2.3") || name.contains("ltx23")
            let tail = name.components(separatedBy: "x").last ?? ""
            return [official ? 1 : 0] + tail.split(whereSeparator: { !$0.isNumber }).compactMap { Int($0) }
        }
        var result: [LTX2Upsampler.Scale: URL] = [:]
        for name in files(below: dir, extensions: ["safetensors"]) {
            guard let url = modelURL(dir, name), let scale = LTX2Upsampler.scale(of: url) else { continue }
            if let current = result[scale], !rank(current).lexicographicallyPrecedes(rank(url)) { continue }
            result[scale] = url
        }
        return result
    }

    /// Loaded LTX package or checkpoint "diffusion_models/…" (kept while the same one is used)
    func loadLTX(_ pkg: String) throws -> LTX2Model {
        if let l = loadedLTX, l.0 == pkg {
            log("  Reusing loaded model · LTX")
            return l.1
        }
        log("  Opening LTX model…")
        let box = pkg.hasPrefix("container:") ? try container(String(pkg.dropFirst(10))) : nil
        guard let url = box?.part("model") ?? (pkg.hasPrefix("diffusion_models/") ? modelURL(diffusionModelsDir, String(pkg.dropFirst(17))) : ltxPackageURL(pkg)) else { throw NodeError("LTX package not found: \(pkg)") }
        let gemma = gemma3Package()?.url ?? sdmlxModels
        clearModelCaches()
        reserveImageMemory(32_000_000_000)
        Memory.clearCache()
        let m = try LTX2Model(package: url, gemmaDir: gemma)
        var upscalers = ltxLatentUpscalers()
        if let own = box?.part("upscaler"), let scale = LTX2Upsampler.scale(of: own) { upscalers[scale] = own }
        m.upscaler15File = upscalers[.x1_5]
        if m.isCheckpoint {
            // ComfyUI single file: the latent upsampler comes from models/latent_upscale_models like in ComfyUI
            // (a container's own copy wins), never from an SDMLX package
            m.upscalerFile = upscalers[.x2]
        } else if box != nil {
            m.upscalerDonors = ltxPackages().compactMap(ltxPackageURL)
            if let own = box?.part("upscaler") { m.upscalerDonors.insert(own.deletingLastPathComponent(), at: 0) }
        }
        loadedLTX = (pkg, m)
        return m
    }

    /// Count in the actual destination so a preview cannot overwrite a cached export.
    func nextOutputFile(prefix rawPrefix: String, ext: String, temporary: Bool = false) throws -> (URL, String, String) {
        let parts = rawPrefix.split(separator: "/", omittingEmptySubsequences: true).map(String.init)
        let base = parts.last ?? "ComfyUI", sub = parts.dropLast().joined(separator: "/")
        guard let folder = safeChild(temporary ? tempDir : outputDir, sub) else { throw NodeError("Invalid filename: \(rawPrefix)") }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let counter = comfyNextCounter(folder: folder, base: base)
        let name = String(format: "%@_%05d_.%@", base, counter, ext)
        return (folder.appending(path: name), sub, name)
    }
}

/// Preserve the original output slots. A one-element slice keeps the IMAGE batch dimension
/// and shares the decoded pixels even when a cached sampler feeds a newly connected node.
private func ltxSamplerResult(_ video: LTX2Video) throws -> NodeResult {
    let frames = SDXLImages(pixels: video.frames)
    guard frames.count > 0 else { throw NodeError("LTX returned no video frames.") }
    let last = SDXLImages(pixels: video.frames[(frames.count - 1)...])
    let audio: Value? = video.audio.map { .audio($0, sampleRate: video.sampleRate) }
    return NodeResult(outputs: [.images(frames), audio, .video(video), .images(last)])
}

private func logLTXTiming(_ phase: String, _ seconds: TimeInterval) {
    log(String(format: "  LTX · %@ · %.2f s", phase, seconds))
}

func ltxNodes(env: Environment) -> [NodeDef] {
    var defs: [NodeDef] = []
    let module = "custom_nodes.sdmlx"

    defs.append(NodeDef(
        name: "SDMLX_LTX2Conditioning", displayName: "🍏 SDMLX LTX-2 Conditioning", category: "SDMLX/Conditioning", pythonModule: module,
        required: [
            ("positive", ["mlx_conditioning"]),
            ("width", ["INT", ["default": 704, "min": 64, "max": 4096, "step": 32]]),
            ("height", ["INT", ["default": 448, "min": 64, "max": 4096, "step": 32]]),
            ("frames", ["INT", ["default": 49, "min": 1, "max": 1025, "step": 8]]),
            ("frame_rate", ["FLOAT", ["default": 24.0, "min": 1.0, "max": 120.0, "step": 1.0]]),
            ("image_strength", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05]]),
        ],
        optional: [("negative", ["mlx_conditioning"]), ("image", ["IMAGE"])],
        outputs: ["mlx_conditioning", "mlx_conditioning", "mlx_latent"], outputNames: ["positive", "negative", "latent"],
        run: { inputs, _ in
            var image: MLXArray?
            if case .images(let i)? = inputs["image"] as? Value { image = i.pixels[0] }
            let frames = max(1, ((asInt(inputs["frames"]) ?? 49) - 1) / 8 * 8 + 1)
            let plan = LTXPlan(width: asInt(inputs["width"]) ?? 704, height: asInt(inputs["height"]) ?? 448, frames: frames,
                               fps: asDouble(inputs["frame_rate"]) ?? 24, image: image, strength: Float(asDouble(inputs["image_strength"]) ?? 1))
            return NodeResult(outputs: [inputs["positive"] as? Value, inputs["negative"] as? Value ?? inputs["positive"] as? Value, .ltxPlan(plan)])
        }))

    var kfRequired: [(String, [Any])] = [
        ("positive", ["mlx_conditioning"]), ("start_image", ["IMAGE"]), ("end_image", ["IMAGE"]),
        ("width", ["INT", ["default": 704, "min": 64, "max": 4096, "step": 32]]),
        ("height", ["INT", ["default": 448, "min": 64, "max": 4096, "step": 32]]),
        ("frames", ["INT", ["default": 49, "min": 9, "max": 1025, "step": 8]]),
        ("frame_rate", ["FLOAT", ["default": 24.0, "min": 1.0, "max": 120.0, "step": 1.0]]),
        ("start_strength", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05]]),
        ("end_strength", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05]]),
    ]
    for (slot, idx) in [8, 16, 24, 32, 40, 41].enumerated() {
        kfRequired.append(("frame_index_\(slot + 1)", ["INT", ["default": idx, "min": 1, "max": 1023, "step": 1]]))
        kfRequired.append(("strength_\(slot + 1)", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05]]))
    }
    defs.append(NodeDef(
        name: "SDMLXLTX2KeyframeConditioning", displayName: "🍏 SDMLX LTX-2 Keyframe Conditioning", category: "SDMLX/Conditioning", pythonModule: module,
        required: kfRequired,
        optional: [("negative", ["mlx_conditioning"])] + (1 ... 6).map { ("image_\($0)", ["IMAGE"]) },
        outputs: ["mlx_conditioning", "mlx_conditioning", "mlx_latent"], outputNames: ["positive", "negative", "latent"],
        run: { inputs, _ in
            func img(_ k: String) -> MLXArray? { if case .images(let i)? = inputs[k] as? Value { return i.pixels[0] }; return nil }
            guard let start = img("start_image"), let end = img("end_image") else { throw NodeError("Keyframes require start_image and end_image.") }
            let frames = max(9, ((asInt(inputs["frames"]) ?? 49) - 1) / 8 * 8 + 1)
            // The sampler applies the selected spatial grid.
            let w = max(64, (asInt(inputs["width"]) ?? 704) / 32 * 32), h = max(64, (asInt(inputs["height"]) ?? 448) / 32 * 32)
            var kfs = [LTX2Model.Keyframe(image: start, index: 0, strength: Float(asDouble(inputs["start_strength"]) ?? 1))]
            var seen = Set<Int>()
            for i in 1 ... 6 {
                guard let im = img("image_\(i)") else { continue }
                let idx = asInt(inputs["frame_index_\(i)"]) ?? 8
                guard idx > 0, idx < frames - 1 else { throw NodeError("Keyframe \(i): frame_index must be between 0 and \(frames - 1).") }
                guard seen.insert(idx).inserted else { throw NodeError("Keyframe indices must be unique.") }
                kfs.append(.init(image: im, index: idx, strength: Float(asDouble(inputs["strength_\(i)"]) ?? 1)))
            }
            kfs.append(.init(image: end, index: frames - 1, strength: Float(asDouble(inputs["end_strength"]) ?? 1)))
            var plan = LTXPlan(width: w, height: h, frames: frames, fps: asDouble(inputs["frame_rate"]) ?? 24, image: nil, strength: 1)
            plan.keyframes = kfs
            return NodeResult(outputs: [inputs["positive"] as? Value, inputs["negative"] as? Value, .ltxPlan(plan)])
        }))

    let scale15 = "2/3 → Full (1.5×)"
    let scale2 = "Half → Full (2×)"
    var sampler = NodeDef(
        name: "SDMLXLTX2Sampler", displayName: "🍏 SDMLX LTX-2 Sampler", category: "SDMLX/Sampling", pythonModule: module,
        description: "distilled: LTX2.3 8+3 Euler/CFG1, Half → Full by default. custom distilled: stage steps and separate Distill LoRA strengths. dev: pure Dev 30 steps/CFG3/STG1 with its token-dependent curve. custom dev: free steps/CFG/STG. Connect last_frame to the image input of a second LTX-2 Conditioning node to continue the shot.",
        required: [
            ("sdmlx_model", ["sdmlx_model"]),
            ("positive", ["mlx_conditioning"]),
            ("negative", ["mlx_conditioning"]),
            ("latent_image", ["mlx_latent"]),
            ("mlx_vae", ["mlx_vae"]),
            ("seed", ["INT", ["default": 42, "min": 0, "max": seedMax, "control_after_generate": true]]),
            // Suite names: model standard (= standard), dev custom (= custom dev), distilled custom (= custom distilled),
            // distilled comfy (8+3 with the Comfy stage-2 curve .85/.725/.4219)
            ("sampling_mode", [["distilled", "dev", "custom distilled", "custom dev", "custom", "model standard", "dev custom", "distilled custom",
                                "distilled comfy", "standard"], ["default": "distilled"]]),
            ("steps", ["INT", ["default": 30, "min": 1, "max": 100, "step": 1, "advanced": true]]),
            ("cfg_scale", ["FLOAT", ["default": 3.0, "min": 0.0, "max": 20.0, "step": 0.1, "advanced": true]]),
            ("stg_scale", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1, "advanced": true]]),
        ],
        outputs: ["IMAGE", "AUDIO", "mlx_latent", "IMAGE"], outputNames: ["frames", "audio", "latent", "last_frame"],
        looseCombos: ["sampling_mode"],
        run: { inputs, ctx in
            guard case .ltxModel(let model, let loras, let modelFace)? = inputs["sdmlx_model"] as? Value else { throw NodeError("Connect an LTX-2.3 package to sdmlx_model.") }
            model.precision = stringInput(inputs, "precision") ?? (ProcessInfo.processInfo.environment["LTX_COMPUTE"] ?? "precise")
            defer { _ = try? model.setLoRAs([]) }
            guard case .ltxText(let prompt, let gemma)? = inputs["positive"] as? Value else {
                throw NodeError("Connect text encoded with the LTX text encoder to positive (SDMLX CLIP Loader type ltx2).")
            }
            guard case .ltxPlan(var plan)? = inputs["latent_image"] as? Value else { throw NodeError("Connect SDMLX LTX-2 Conditioning to latent_image.") }
            var completed = false
            defer {
                if !completed { model.releaseWeights() }
                else if model.hasTransformer || model.retainedTextBytes > 0 {
                    log("  LTX · kept for reuse · transformer \(model.hasTransformer ? "yes" : "no") · connector \(gbString(model.retainedTextBytes))")
                }
            }
            // Account for adapters before allocating them. A stage override
            // reuses the same tensors and only changes their multipliers.
            let adapterBytes = Set(loras.map(\.path)).reduce(0) { total, path in
                let attrs = try? FileManager.default.attributesOfItem(atPath: path)
                return total + ((attrs?[.size] as? NSNumber)?.intValue ?? 0)
            }
            _ = try model.withGemma(gemma)
            if ctx.env.hasKeptGenerator {
                let pixels = Double(plan.width) * Double(plan.height) * Double(plan.frames)
                ctx.env.reserveImageMemory(LTX2Model.workingReserve(pixels: pixels) + adapterBytes)
            }
            try model.prepareReuse(automatic: !ctx.env.economicalMemory && currentPolicy.keepsTextEncoderIfItFits,
                                   available: ctx.env.imageMemoryBudget - adapterBytes,
                                   width: plan.width, height: plan.height, frames: plan.frames)
            if model.streamsGemma { log("  LTX · Gemma 3 BF16 · streaming one layer at a time") }
            let mode = stringInput(inputs, "sampling_mode") ?? "distilled"
            let seed = asUInt64(inputs["seed"]) ?? 42
            let resolution = stringInput(inputs, "resolution_mode") ?? scale2
            let spatialScale: LTX2Upsampler.Scale = resolution == scale15 ? .x1_5 : .x2
            let preview = ltxLivePreview(inputs, ctx, fps: plan.fps)
            // FaceID (compact node on the model, or FaceID Conditioning on the latent): Suite rules
            if modelFace != nil && plan.face != nil { throw NodeError("Use either the compact LTX FaceID node or FaceID Conditioning.") }
            let face = modelFace ?? plan.face
            if face != nil {
                guard !model.is25 else { throw NodeError("FaceID requires LTX-2.3. LTX-2.5 is unsupported.") }
                guard plan.keyframes.isEmpty else { throw NodeError("FaceID and keyframes cannot be combined.") }
                guard !(mode.contains("dev") || (model.isDev && !loras.contains(where: { $0.path.lowercased().contains("distill") || $0.path.lowercased().contains("dmd") }))) else { throw NodeError("FaceID requires the distilled sampler (Dev with a Distill LoRA, or Distilled).") }
                guard loras.filter({ isFaceIDLoRA($0.path) }).count == 1 else {
                    throw NodeError("Load Best_FaceID_v1.0_LoRA exactly once using SDMLX LoRA Loader or the compact FaceID node.")
                }
                guard prompt.drop(while: { $0.isWhitespace }).hasPrefix("ref_t2v:") else {
                    throw NodeError("Start the FaceID prompt with ref_t2v: as in the training workflow.")
                }
                let grid = spatialScale == .x1_5 ? 32 : 64
                guard plan.width % grid == 0, plan.height % grid == 0 else { throw NodeError("FaceID requires width and height divisible by \(grid).") }
            }
            func isDistill(_ l: LoRASpec) -> Bool { let p = l.path.lowercased(); return p.contains("distill") || p.contains("dmd") }
            // Suite: "model standard" on a Dev package without Distill LoRA = pure Dev (30 steps, CFG 3, STG 1)
            let devRoute = mode.contains("dev") || ((mode == "model standard" || mode == "standard") && model.isDev && !loras.contains(where: isDistill))
            if !plan.keyframes.isEmpty {
                if spatialScale == .x2 {
                    plan.width = plan.width / 64 * 64
                    plan.height = plan.height / 64 * 64
                }
                // keyframe interpolation: dev stage 1 with guidance, distill LoRA for stage 2 (like the Suite)
                guard model.isDev || model.isCheckpoint else { throw NodeError("Keyframes require a Dev package (e.g. sulphur dev) and a Distill LoRA.") }
                let refine = loras.filter(isDistill)
                guard !refine.isEmpty else { throw NodeError("Load a Distill LoRA with SDMLX LoRA Loader for keyframes (e.g. ltx-2.3-22b-distilled-lora-384).") }
                try model.setLoRAs(loras.filter { !isDistill($0) })
                var g = LTX2Guidance()
                if case .ltxText(let neg, _)? = inputs["negative"] as? Value, !neg.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, neg != prompt {
                    g.negative = neg
                }
                let t0 = Date()
                let refineCurve = try ltxRefinement(inputs, base: LTX2Model.stage2Sigmas)
                let video = try model.generateKeyframes(prompt: prompt, keyframes: plan.keyframes, width: plan.width, height: plan.height, frames: plan.frames,
                                                   fps: plan.fps, seed: seed, spatialScale: spatialScale, refineSigmas: refineCurve, guidance: g, refineLoRAs: refine, preview: preview, timing: logLTXTiming, progress: ctx.progress)
                log(String(format: "  LTX-2.3 keyframes %d×%d, %d frames, %d images: %.1f s, peak %@", plan.width, plan.height, plan.frames,
                           plan.keyframes.count, Date().timeIntervalSince(t0), gbString(peakMonitor.take())))
                completed = true
                return try ltxSamplerResult(video)
            }
            if devRoute {
                try model.setLoRAs(loras)
                // pure Dev: one stage at full resolution, CFG/STG/modality guidance, token dependent schedule
                let custom = mode == "custom dev" || mode == "dev custom"
                let steps = custom ? asInt(inputs["steps"]) ?? 30 : 30
                var g = LTX2Guidance(videoCFG: custom ? Float(asDouble(inputs["cfg_scale"]) ?? 3) : 3, stg: custom ? Float(asDouble(inputs["stg_scale"]) ?? 1) : 1)
                if case .ltxText(let neg, _)? = inputs["negative"] as? Value, !neg.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, neg != prompt {
                    g.negative = neg
                }
                let w = max(32, plan.width / 32 * 32), h = max(32, plan.height / 32 * 32)
                var sig = LTX2Guidance.schedule(steps: steps, tokens: (plan.frames + 7) / 8 * (w / 32) * (h / 32))
                if let external = try ltxCurve(inputs, "sigmas") { sig = external }
                let t0 = Date()
                log("  LTX Dev · \(sig.count - 1) steps")
                let video = try model.generate(prompt: prompt, width: w, height: h, frames: plan.frames, fps: plan.fps, seed: seed, sigmas: sig,
                                           image: plan.image, imageStrength: plan.strength, guidance: g, preview: preview, timing: logLTXTiming, progress: ctx.progress)
                log(String(format: "  LTX-2.3 Dev %d×%d, %d frames, %d steps: %.1f s, peak %@", w, h, plan.frames, sig.count - 1,
                           Date().timeIntervalSince(t0), gbString(peakMonitor.take())))
                completed = true
                return try ltxSamplerResult(video)
            }
            if model.isDev && !loras.contains(where: { $0.path.lowercased().contains("distill") || $0.path.lowercased().contains("dmd") }) {
                throw NodeError("For distilled sampling with the Dev package, load a Distill LoRA such as ltx-2.3-22b-distilled-lora-384. Otherwise select dev or custom dev.")
            }
            let custom = mode.contains("custom")
            let steps = custom ? max(1, asInt(inputs["stage1_steps"]) ?? 8) : 8
            let s1 = try ltxCurve(inputs, "sigmas") ?? resample(LTX2Model.distilledSigmas, steps: steps)
            let n2 = custom ? max(0, asInt(inputs["stage2_steps"]) ?? 3) : 3
            let base: [Float] = mode == "distilled comfy" ? [0.85, 0.725, 0.4219, 0]
                : (n2 == 3 ? model.defaultRefineSigmas : LTX2Model.stage2Sigmas)
            let s2 = try ltxRefinement(inputs, base: base, steps: n2)
            // Suite: "Full" runs both stages at full size; LTX-2.5 keeps its own Half → Full recipe
            let twoStage = !s2.isEmpty, fullResolution = resolution == "Full" && !model.is25
            log("  LTX · stage 1: \(s1.count - 1) steps" + (twoStage ? " · stage 2: \(s2.count - 1) steps" : " · refinement off"))
            try configureLTXStages(model, loras: loras, inputs: inputs, custom: custom, twoStage: s2.count > 1)
            let faceID = try face.map { try env.ltxFaceID($0) }
            let t0 = Date()
            let video = try model.generate(prompt: prompt, width: plan.width, height: plan.height, frames: plan.frames, fps: plan.fps,
                                       seed: seed, twoStage: twoStage, fullResolution: fullResolution, spatialScale: spatialScale, sigmas: s1, refineSigmas: s2,
                                       image: plan.image, imageStrength: plan.strength, faceID: faceID, preview: preview, timing: logLTXTiming, progress: ctx.progress)
            log(String(format: "  LTX-%@ %d×%d, %d Frames%@%@: %.1f s, peak %@", model.is25 ? "2.5" : "2.3", plan.width, plan.height, plan.frames, twoStage ? (fullResolution ? " (two stages, both at full resolution)" : " (two stages)") : "",
                       face == nil ? "" : (faceID?.arcface == nil ? ", FaceID" : ", FaceID + ArcFace"), Date().timeIntervalSince(t0), gbString(peakMonitor.take())))
            completed = true
            return try ltxSamplerResult(video)
        })
    sampler.optional = [
        ("stage1_steps", ["INT", ["default": 8, "min": 1, "max": 100, "advanced": true]]),
        ("stage2_steps", ["INT", ["default": 3, "min": 0, "max": 100, "advanced": true]]),
        ("stage1_sampler", [["euler", "euler_ancestral_cfg_pp"], ["default": "euler", "advanced": true]]),
        ("stage2_sampler", [["euler", "euler_ancestral_cfg_pp"], ["default": "euler", "advanced": true]]),
        ("sigma_schedule", [["distilled curve", "linear"], ["default": "distilled curve", "advanced": true]]),
        ("stage1_distill_strength", ["FLOAT", ["default": -1.0, "min": -1.0, "max": 10.0, "step": 0.05, "advanced": true,
                                           "tooltip": "Custom distilled stage 1. Override one separate Distill, DMD or CondSafe LoRA. -1 uses the loader strength. 0 disables it for this stage. Merged weights are fixed."]]),
        ("stage2_distill_strength", ["FLOAT", ["default": -1.0, "min": -1.0, "max": 10.0, "step": 0.05, "advanced": true,
                                           "tooltip": "Custom distilled stage 2. Override one separate Distill, DMD or CondSafe LoRA. -1 uses the loader strength. 0 disables it for this stage. Merged weights are fixed."]]),
        ("resolution_mode", [[scale2, scale15, "Full", "Half → Full", "legacy"], ["default": scale2, "advanced": true,
            "tooltip": "LTX-2.3 two-stage sampling. 2× starts at half size. 1.5× starts near two thirds and needs the LTX-2.3 spatial x1.5 model in latent_upscale_models. Full skips upscaling for distilled sampling. Keyframes always use a spatial upsampler."]]),
        ("sigmas", ["SIGMAS"]),
        ("refine_sigmas", ["SIGMAS"]),
        // Swift only: FP32 like the Suite (default) or BF16 (~30 % faster sampling, details drift)
        ("precision", [["precise", "fast"], ["default": "precise", "advanced": true,
                                               "tooltip": "Precise uses FP32 like the SDMLX Suite. Fast uses BF16 for roughly 30% faster steps. Fine details may change."]]),
    ]
    // Append after all existing widgets so saved workflows keep their positional values.
    sampler.optional.append(("preview", ["BOOLEAN", ["default": true,
        "tooltip": "Show a short loop in the sampler or SDMLX Live Preview during generation. Set the global preview method to None to disable it."]]))
    sampler.optional.append(("refine_denoise", ["FLOAT", ["default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "advanced": true,
        "tooltip": "Scale stage 2 noise without changing the step count. 1 uses the original curve. 0 skips refinement but keeps spatial upscaling. Connected refine_sigmas takes priority."]]))
    defs.append(sampler)

    defs.append(NodeDef(
        name: "SDMLXRIFEFrameInterpolate", displayName: "🍏 SDMLX RIFE Frame Interpolate (MLX)", category: "SDMLX/Video", pythonModule: module,
        required: [("images", ["IMAGE"]), ("multiplier", ["INT", ["default": 2, "min": 2, "max": 16]]),
                   ("scale", [[0.25, 0.5, 1.0, 2.0, 4.0], ["default": 1.0]])],
        outputs: ["IMAGE"], outputNames: ["images"],
        looseCombos: ["scale"],
        run: { inputs, ctx in
            guard case .images(let imgs)? = inputs["images"] as? Value else { throw NodeError("Missing images") }
            guard let url = env.modelURL(env.modelsRoot.appending(path: "rife"), "RIFE-4.25/model.safetensors") ?? RIFE.defaultWeights() else {
                throw NodeError("For frame interpolation, put model.safetensors from huggingface.co/mlx-community/RIFE-4.25 in models/rife/RIFE-4.25. The LTX-2.3 Text to Video + RIFE template offers this download.")
            }
            let t0 = Date()
            let out = try RIFE(url: url).interpolate(frames: imgs.pixels, multiplier: asInt(inputs["multiplier"]) ?? 2,
                                                     scale: Float(asDouble(inputs["scale"]) ?? 1), progress: ctx.progress)
            log(String(format: "  RIFE %d → %d Frames: %.1f s", imgs.pixels.dim(0), out.dim(0), Date().timeIntervalSince(t0)))
            return NodeResult(outputs: [.images(SDXLImages(pixels: out))])
        }))

    // MARK: ComfyUI video
    defs.append(NodeDef(
        name: "CreateVideo", displayName: "Create Video", category: "image/video", pythonModule: "comfy_extras.nodes_video",
        required: [("images", ["IMAGE"]), ("fps", ["FLOAT", ["default": 30.0, "min": 1.0, "max": 120.0, "step": 1.0]])],
        optional: [("audio", ["AUDIO"]), ("bit_depth", [["auto", 8, 10], ["default": "auto"]]),
                   ("color_space", [["sRGB", "HDR", "HDR PQ"], ["default": "sRGB"]]),
                   ("chroma_subsampling", [["auto", "4:2:0", "4:2:2", "4:4:4"], ["default": "auto"]]),
                   ("codec", [["none", "h264", "h265", "prores", "av1"], ["default": "none"]])],
        outputs: ["VIDEO"], outputNames: ["VIDEO"],
        looseCombos: ["bit_depth", "color_space", "chroma_subsampling", "codec"],
        run: { inputs, _ in
            guard case .images(let imgs)? = inputs["images"] as? Value else { throw NodeError("Missing images") }
            var audio: MLXArray?, rate = 48000
            if case .audio(let a, let r)? = inputs["audio"] as? Value { audio = a; rate = r }
            var v = LTX2Video(frames: imgs.pixels, audio: audio, fps: asDouble(inputs["fps"]) ?? 30)
            v.sampleRate = rate
            return NodeResult(outputs: [.video(v)])
        }))
    defs.append(NodeDef(
        name: "SaveVideo", displayName: "Save Video", category: "image/video", pythonModule: "comfy_extras.nodes_video",
        required: [("video", ["VIDEO"]), ("filename_prefix", ["STRING", ["default": "video/ComfyUI"]])],
        optional: [("format", [["auto", "mp4"], ["default": "auto"]]), ("codec", [["auto", "h264"], ["default": "auto"]])],
        outputs: [], outputNames: [], outputNode: true,
        looseCombos: ["format", "codec"],
        run: { inputs, ctx in
            guard case .video(let v)? = inputs["video"] as? Value else { throw NodeError("Missing video") }
            let (url, sub, name) = try env.nextOutputFile(prefix: stringInput(inputs, "filename_prefix") ?? "video/ComfyUI", ext: "mp4")
            try VideoWriter.writeMP4(v, to: url, metadata: ctx.videoTags)
            log("  Saved video: \(sub.isEmpty ? name : sub + "/" + name)")
            return NodeResult(outputs: [], ui: ["images": [["filename": name, "subfolder": sub, "type": "output"]], "animated": [true]])
        }))
    return defs
}

private func ltxCurve(_ inputs: [String: Any], _ key: String) throws -> [Float]? {
    guard case .sigmas(let curve)? = inputs[key] as? Value else { return nil }
    guard curve.count >= 2, curve.allSatisfy({ $0.isFinite && (0...1).contains($0) }),
          zip(curve, curve.dropFirst()).allSatisfy({ $0 > $1 }) else {
        throw NodeError("LTX \(key) needs at least two decreasing sigma values between 1 and 0.")
    }
    return curve
}

/// [] means a single full-size pass. [0] keeps Half → Full upscaling without re-noising.
private func ltxRefinement(_ inputs: [String: Any], base: [Float], steps: Int = 3) throws -> [Float] {
    if let external = try ltxCurve(inputs, "refine_sigmas") {
        log("  LTX refinement · external curve · start sigma \(external[0])")
        return external
    }
    guard steps > 0 else { return [] }
    let strength = Float(asDouble(inputs["refine_denoise"]) ?? 1)
    guard (0...1).contains(strength) else { throw NodeError("Refine denoise must be between 0 and 1.") }
    let curve = resample(base, steps: steps)
    if strength == 1 { return curve }
    log("  LTX refinement · denoise \(strength) · start sigma \(curve[0] * strength)")
    return strength == 0 ? [0] : curve.map { $0 * strength }
}

/// Only an external distillation adapter can be changed. Ignore folder names,
/// since a DMD folder can also contain character, motion or FaceID adapters.
private func configureLTXStages(_ model: LTX2Model, loras: [LoRASpec], inputs: [String: Any],
                                custom: Bool, twoStage: Bool) throws {
    let first = custom ? Float(asDouble(inputs["stage1_distill_strength"]) ?? -1) : -1
    let second = custom && twoStage ? Float(asDouble(inputs["stage2_distill_strength"]) ?? -1) : -1
    guard first >= 0 || second >= 0 else { return try model.setLoRAs(loras) }

    let targets = loras.indices.filter { i in
        let file = URL(fileURLWithPath: loras[i].path).lastPathComponent.lowercased()
        return (file.contains("distill") || file.contains("dmd") || file.contains("condsafe"))
            && !isFaceIDLoRA(loras[i].path)
    }
    guard let index = targets.first else {
        log("  LTX: no separate Distill, DMD or CondSafe LoRA detected. Stage strengths skipped. Merged weights are fixed.")
        return try model.setLoRAs(loras)
    }
    guard targets.count == 1 else {
        throw NodeError("Multiple distillation LoRAs. Load just one for stage overrides, or leave both strengths at -1 to use the loaders.")
    }
    let adapter = loras[index]
    let s1 = first >= 0 ? first : adapter.strength
    let s2 = second >= 0 ? second : adapter.strength
    var adjusted = loras
    adjusted[index] = LoRASpec(path: adapter.path, strength: s1)
    let refine = twoStage && s2 != s1 ? [adapter.path: s2] : [:]
    let file = URL(fileURLWithPath: adapter.path).lastPathComponent
    log("  LTX Distill: \(file) · stage 1: \(s1)" + (twoStage ? " · stage 2: \(s2)" : ""))
    try model.setLoRAs(adjusted, refineStrengths: refine)
}

/// Interpolates a sigma curve to another step count (piecewise linear over the step index).
func resample(_ s: [Float], steps: Int) -> [Float] {
    let n = s.count - 1
    if steps == n { return s }
    return (0 ... steps).map { i in
        let x = Float(i) / Float(steps) * Float(n)
        let a = min(n - 1, Int(x)), t = x - Float(a)
        return s[a] * (1 - t) + s[a + 1] * t
    }
}
