import ComfyStorage
// Folders, loaded models and image saving.

import Foundation
import MLX
import SDXLEngine

final class Environment: @unchecked Sendable {
    let sdmlxModels: URL  // read only: the .sdmlx packages
    let lorasDir: URL  // read only
    let checkpointsDir: URL  // read only: original single-file checkpoints
    let configDir: URL
    let frontendDir: URL
    let dataDir: URL
    var outputDir: URL { customOutput ?? dataDir.appending(path: "output") }
    private let customOutput: URL?
    var inputDir: URL { customInput ?? dataDir.appending(path: "input") }
    private let customInput: URL?
    var tempDir: URL { AppDataPaths.server?.previews ?? dataDir.appending(path: "temp") }
    var userDir: URL { AppDataPaths.server?.session ?? dataDir.appending(path: "user/default") }
    var workflowsDir: URL { AppDataPaths.server?.workflows ?? userDir.appending(path: "workflows") }

    // Only touched from the execution thread.
    private var loaded: (name: String, model: SDXLModel)?
    private var loadedFlow: (name: String, model: FlowImageModel)?
    private var loadedText: (name: String, encoder: StandaloneTextEncoder)?
    // A generator can coexist with the separate CLIP used for image conditioning.
    // Only the execution thread touches either slot. No model is loaded just to fill it.
    private var keptGenerator: StandaloneTextEncoder?
    private var generatorTicket: WiredMemoryTicket?
    var hasKeptGenerator: Bool { keptGenerator != nil }
    var loadedLTX: (String, LTX2Model)?
    var controlNets: [SDXLControlNet] = []  // the last two used
    var clipVisions: [CLIPVision] = []
    var modelPatches: [FlowControlNet] = []  // Fun ControlNets, the last two used
    /// unloads every model (ComfyUI's /free)
    func freeModels() {
        dropKeptGenerator("manual unload")
        clearModelCaches()
        log("  Models unloaded and memory released")
    }

    func clearModelCaches() {
        loaded = nil; loadedFlow = nil; loadedLTX = nil; loadedText = nil; AneLinearCache.clear()
        controlNets = []; clipVisions = []; modelPatches = []; IPAdapter.clearCache()
        resultCache.removeAll()
        generatedTextCache.removeAll()
        Memory.clearCache()
    }
    /// macOS reports memory pressure while the queue is idle: give memory back to other apps.
    /// warning: text encoders, prompt generator and the MLX buffer cache (all reload by themselves when needed);
    /// critical: every model as well. Generated prompts and encoded texts stay cached.
    func relieveMemoryPressure(critical: Bool) {
        dropKeptGenerator("memory pressure")
        loadedLTX?.1.releaseWeights()
        if critical {
            controlNets = []; clipVisions = []; modelPatches = []; IPAdapter.clearCache()
            loaded = nil; loadedFlow = nil; loadedLTX = nil; loadedText = nil; AneLinearCache.clear()
        } else {
            loaded?.model.unloadTextEncoders()
            loadedFlow?.model.releaseTextEncoder()
            loadedText?.encoder.releaseTextEncoder()
        }
        resultCache.trim(to: critical ? 32 << 20 : 128 << 20)
        Memory.clearCache()
        log("  Memory pressure (\(critical ? "critical" : "warning")): \(critical ? "models" : "text encoder") unloaded, cache cleared")
    }

    /// further read-only model folders (ComfyUI "models" folders: checkpoints, loras, SDMLX, ...), e.g. Comfy Desktop's shared models
    var extraModelRoots: [URL] = []
    /// further read-only SDMLX folders (--sdmlx-extra)
    var sdmlxExtra: [URL] = []
    var sdmlxRoots: [URL] {
        var out = [sdmlxModels] + sdmlxExtra
        for r in extraModelRoots { let u = r.appending(path: "SDMLX"); if !out.contains(u) { out.append(u) } }
        return out
    }
    static let categoryAliases: [String: [String]] = ["text_encoders": ["text_encoders", "clip"], "clip": ["clip", "text_encoders"],
                                                      "diffusion_models": ["diffusion_models", "unet"], "unet": ["unet", "diffusion_models"],
                                                      "controlnet": ["controlnet", "t2i_adapter"]]
    /// `dir` plus the same model folder in every extra model root (existing folders only)
    func equivalents(_ dir: URL) -> [URL] {
        var rel: String?
        // standardizedFileURL drops "/private" only from paths that exist, so a missing folder would not match its root
        func plain(_ u: URL) -> String {
            let p = u.standardizedFileURL.path
            return p.hasPrefix("/private/") ? String(p.dropFirst("/private".count)) : p
        }
        let d = plain(dir)
        if d == plain(lorasDir) { rel = "loras" }
        else if d == plain(checkpointsDir) { rel = "checkpoints" }
        else {
            let base = plain(modelsRoot) + "/"
            if d.hasPrefix(base) { rel = String(d.dropFirst(base.count)) }
        }
        guard let rel, !extraModelRoots.isEmpty else { return [dir] }
        var out = [dir]
        let first = String(rel.split(separator: "/").first ?? "")
        let rest = rel.split(separator: "/").dropFirst().joined(separator: "/")
        for root in extraModelRoots {
            for cat in Self.categoryAliases[first] ?? [first] {
                let u = rest.isEmpty ? root.appending(path: cat) : root.appending(path: cat).appending(path: rest)
                var isDir: ObjCBool = false
                if FileManager.default.fileExists(atPath: u.path, isDirectory: &isDir), isDir.boolValue,
                   !out.contains(where: { $0.standardizedFileURL.path == u.standardizedFileURL.path }) { out.append(u) }
            }
        }
        return out
    }
    /// a file listed by files(below: dir) -> its URL (first model root that has it)
    func modelURL(_ dir: URL, _ rel: String) -> URL? {
        for d in equivalents(dir) { if let u = safeChild(d, rel), FileManager.default.fileExists(atPath: u.path) { return u } }
        return nil
    }
    /// relative package path -> URL in the first SDMLX folder that has it
    func sdmlxPackageURL(_ rel: String) -> URL? {
        for r in sdmlxRoots { if let u = safeChild(r, rel), FileManager.default.fileExists(atPath: u.path) { return u } }
        return nil
    }

    /// SDMLX_CLIPLoader: a text encoder on its own (kept loaded while the same one is used).
    /// Like the Suite before a prompt-enhancer run: unload the image models (only when text is really generated).
    func unloadImageModels() {
        // the job may still hold the model object (loader output): free its text encoders explicitly
        loaded?.model.unloadTextEncoders(); loadedFlow?.model.releaseTextEncoder()
        loaded = nil; loadedFlow = nil; loadedLTX = nil; AneLinearCache.clear()
        Memory.clearCache()
    }

    /// Mirror of unloadImageModels: when an image model is loaded, the prompt generator's weights (Qwen3.5/3.8 PE up to
    /// ~20 GB, Gemma 3) are freed, as the Suite's separate prompt process does when it exits. The encoder object stays,
    /// its generated texts stay cached, and the weights are read again only when new text has to be generated.
    func releaseGenerators() {
        guard let t = loadedText, t.encoder.isPromptGenerator else { return }
        t.encoder.releaseTextEncoder()
        log("  Unloaded prompt generator (\(t.encoder.family))")
    }

    // MLX coordinates a process-wide Metal residency budget. Request it while
    // the generator is the only large allocation, before loading image weights.
    // Avoid pinning unrelated models or the reusable MLX buffer cache.
    private func beginGeneratorResidency(bytes: Int) {
        guard #available(macOS 15, *), !PromptQueue.cpuOnly, generatorTicket == nil,
              bytes > 0, let recommended = GPU.maxRecommendedWorkingSetBytes() else { return }
        Memory.clearCache()
        let live = Memory.activeMemory
        let ram = Int(ProcessInfo.processInfo.physicalMemory)
        let requested = live + (64 << 20)  // Metal allocation rounding and the MLX heap
        guard live <= bytes + (512 << 20), requested <= min(ram * 2 / 5, recommended / 2),
              systemAvailableMemory() >= 4_000_000_000 else {
            log("  Prompt generator retained without Metal residency (memory budget)")
            return
        }
        let ticket = WiredMemoryTicket(size: requested, policy: WiredMaxPolicy())
        generatorTicket = ticket
        changeGeneratorResidency(ticket, start: true)
    }

    private func endGeneratorResidency() {
        guard let ticket = generatorTicket else { return }
        generatorTicket = nil
        changeGeneratorResidency(ticket, start: false)
    }

    // Only the dedicated prompt worker waits here. Finish the change before
    // another model can allocate buffers or reuse the generator's memory.
    private func changeGeneratorResidency(_ ticket: WiredMemoryTicket, start: Bool) {
        let done = DispatchSemaphore(value: 0)
        Task.detached {
            defer { done.signal() }
            let limit = start ? await ticket.start() : await ticket.end()
            log("  Metal residency budget · \(gbString(limit))")
        }
        done.wait()
    }

    func dropKeptGenerator(_ reason: String) {
        guard let encoder = keptGenerator else { return }
        endGeneratorResidency()
        keptGenerator = nil
        encoder.releaseTextEncoder()
        log("  Unloaded prompt generator (\(encoder.family)) · \(reason)")
    }

    // The generator is optional. Do not count its resident weights as memory
    // available to the image model. Leave at least a quarter of RAM for macOS
    // and other apps when a second model is retained.
    var imageMemoryBudget: Int {
        let available = physFootprint() + systemAvailableMemory()
        guard let keptGenerator else { return available }
        return max(0, min(available, Int(ProcessInfo.processInfo.physicalMemory) * 3 / 4) - keptGenerator.generatorBytes)
    }

    func reserveImageMemory(_ required: Int) {
        guard hasKeptGenerator else { return }
        let budget = imageMemoryBudget
        let available = systemAvailableMemory()
        if budget < required || available < 4_000_000_000 {
            dropKeptGenerator("image memory budget \(gbString(budget)), required \(gbString(required)), free \(gbString(available))")
        }
    }

    private func reserveFlowMemory(_ model: FlowImageModel, working: Int = 4_000_000_000) {
        guard hasKeptGenerator else { return }
        // The text encoder can be released before sampling. The transformer
        // and working buffers must still fit, even in Low Memory mode.
        let weights = max(loadedSize(model.transformerURL), model.textEncoderURL.map(loadedSize) ?? 0)
        reserveImageMemory(weights + working)
    }

    private func cachedEncoder(_ key: String) -> StandaloneTextEncoder? {
        if let keptGenerator, keptGenerator.cacheKey == key { return keptGenerator }
        if let t = loadedText, t.name == key { return t.encoder }
        return nil
    }

    // Apply the switch before looking up generated text, including a change
    // of just the switch that should not cause another inference.
    func selectGenerator(_ encoder: StandaloneTextEncoder, keep: Bool) {
        if keptGenerator !== encoder { dropKeptGenerator("generator changed") }
        if !keep, keptGenerator === encoder {
            endGeneratorResidency()
            keptGenerator = nil
            loadedText = (encoder.cacheKey, encoder)
        }
        if keep, encoder.generatorBytes > 0, keptGenerator == nil {
            if loadedText?.encoder === encoder { loadedText = nil }
            keptGenerator = encoder
            beginGeneratorResidency(bytes: encoder.generatorBytes)
            log("  Keeping prompt generator (\(encoder.family)) · \(gbString(encoder.generatorBytes))")
        }
    }

    // A changed prompt needs conditioning again, even if the previous sampler
    // released the text encoder. Budget the overlap before starting generation.
    private func combinedImageBytes(_ model: FlowImageModel) -> Int {
        let separate = loadedText.flatMap { $0.encoder.family == model.family ? $0.encoder.weightsURL : nil }
        let working = 12_000_000_000
        return loadedSize(model.transformerURL) + ((separate ?? model.textEncoderURL).map(loadedSize) ?? 0) + working
    }

    func prepareGenerator(_ encoder: StandaloneTextEncoder) {
        if keptGenerator === encoder {
            let needsRoom = loadedFlow.map { combinedImageBytes($0.model) > imageMemoryBudget } ?? false
            if needsRoom || systemAvailableMemory() < 4_000_000_000 {
                log("  Releasing image model to make room for prompt generation and conditioning")
                unloadImageModels()
            }
            log("  Reusing loaded prompt generator (\(encoder.family))")
        } else if encoder.isPromptGenerator {
            unloadImageModels()
        }
    }

    private let memoryLock = NSLock()
    private var _economical = false
    /// The app's memory setting (Settings > Speicher), effective from the next run
    var economicalMemory: Bool {
        get { memoryLock.lock(); defer { memoryLock.unlock() }; return _economical }
        set { memoryLock.lock(); _economical = newValue; memoryLock.unlock() }
    }

    /// The memory policy for right now; COMFY_SWIFT_MEMORY_ASSIST overrides it for tests.
    func memoryPolicy() -> MemoryPolicy {
        if let forced = ProcessInfo.processInfo.environment["COMFY_SWIFT_MEMORY_ASSIST"] { return .forAssist(forced) }
        return .current(economical: economicalMemory, available: imageMemoryBudget)
    }

    /// Before each prompt: models that are still loaded follow the setting and the memory that is free now.
    func updateMemoryPolicy() {
        let policy = memoryPolicy()
        currentPolicy = policy
        if !policy.keepsTextEncoderIfItFits { loadedLTX?.1.releaseWeights() }
        if let m = loaded?.model, m.policy != policy { m.policy = policy }
        loadedFlow?.model.policy = policy
    }

    /// Memory for finished results (images, latents, encoded text) that an unchanged workflow takes instead of computing again
    var resultCacheLimit: Int { economicalMemory ? 256 << 20 : 1 << 30 }

    /// Size and date of the weight files a literal input names, so a file replaced under the same name counts as a change.
    func weightFileVersions(_ value: Any) -> [String] {
        if let list = value as? [Any] { return list.flatMap(weightFileVersions) }
        if let d = value as? JSON { return d.keys.sorted().flatMap { weightFileVersions(d[$0]!) } }
        guard let name = value as? String, name.hasSuffix(".safetensors") || name.hasSuffix(".gguf") else { return [] }
        for dir in [lorasDir, checkpointsDir, sdmlxModels, vaeDir, diffusionModelsDir, textEncodersDir, modelsRoot] {
            guard let u = modelURL(dir, name)?.resolvingSymlinksInPath(), let a = try? FileManager.default.attributesOfItem(atPath: u.path) else { continue }
            return ["\((a[.size] as? Int) ?? 0)@\((a[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0)"]
        }
        return []
    }

    /// Frees the text encoder (8–16 GB) before an image model is loaded or runs: the model's own one and the one of a
    /// separate CLIP loader. It reads its weights again when a new prompt has to be encoded; encoded prompts stay.
    /// Automatic mode keeps it when both models and the working memory fit into what the Mac has free right now.
    func releaseTextEncodersForSampling(_ model: FlowImageModel, pixels: Double) {
        if model.policy.keepsTextEncoderIfItFits {
            let needed = combinedImageBytes(model)
            let available = imageMemoryBudget
            let fits = needed <= available
            model.policy.releaseTextEncoderForSampling = !fits
            model.policy.cacheLimit = fits ? MemoryPolicy.performance(ram: 0).cacheLimit : MemoryPolicy.economical.cacheLimit
            if !fits { log("  Memory: \(gbString(available)) available, \(gbString(needed)) required. Unloading the text encoder.") }
        }
        if model.policy.unloadTextEncoders || model.policy.releaseTextEncoderForSampling {
            model.releaseTextEncoder()
            loadedText?.encoder.releaseTextEncoder()
        } else if let t = loadedText, t.encoder.family != model.family {
            t.encoder.releaseTextEncoder()  // a prompt generator or another family's encoder is of no use for this run
        }
        if hasKeptGenerator {
            // Increase the reserve for large images and batches.
            reserveFlowMemory(model, working: max(4_000_000_000, Int(min(256e9, pixels * 3_000))))
        }
    }

    /// Memory a weight file needs once loaded (text encoders turn FP8 into BF16).
    private func loadedSize(_ url: URL) -> Int {
        let size = (try? FileManager.default.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)[.size] as? Int) ?? 0
        let fp8 = size > 0 && url.pathExtension.lowercased() == "safetensors" && (safetensorsHeaderString(url) ?? "").contains("F8_E")
        return fp8 && url.path.contains("text_encoder") ? size * 2 : size
    }

    /// Prompt enhancer (Qwen3.5 / Qwen3.8 MLX folder), loaded lazily on its first generation.
    func loadLanguageModel(_ source: LLMSource) -> StandaloneTextEncoder {
        let key = "llm:" + source.url.path
        if let encoder = cachedEncoder(key) { return encoder }
        loadedText?.encoder.releaseTextEncoder()
        let encoder = source.encoder(in: self)
        encoder.cacheKey = key
        loadedText = (key, encoder)
        log("  LLM: \(source.url.lastPathComponent) [\(source.capabilities)]")
        return encoder
    }

    func loadPromptEnhancer(_ dir: URL, key: String) throws -> StandaloneTextEncoder {
        let k = "pe:" + key
        if let encoder = cachedEncoder(k) { return encoder }
        loadedText = nil
        Memory.clearCache()
        let te = StandaloneTextEncoder.qwen35(directory: dir)
        te.cacheKey = k
        loadedText = (k, te)
        return te
    }

    /// Gemma 3 (LTX-2.3 CLIP) as prompt generator; other models are unloaded first like in the Suite.
    func loadGemmaGenerator(_ dir: URL) throws -> StandaloneTextEncoder {
        let k = "gemma3:" + dir.path
        if let encoder = cachedEncoder(k) { return encoder }
        loadedText = nil
        Memory.clearCache()
        let te = StandaloneTextEncoder.gemma3(directory: dir)
        te.cacheKey = k
        loadedText = (k, te)
        return te
    }

    func loadTextEncoder(_ name: String, type: String) throws -> StandaloneTextEncoder {
        // a language model folder (Qwen4 / Qwen3.8 / Qwen3.5 below text_encoders) in the CLIP loader: whatever the type,
        // it is the prompt generator (generation only, no conditioning), shared with SDMLX_CLIPLoader
        if let m = qwen35Models()[name] { return try loadPromptEnhancer(m.url, key: name) }
        let key = type + ":" + name
        if let encoder = cachedEncoder(key) { return encoder }
        loadedText = nil
        Memory.clearCache()
        let te: StandaloneTextEncoder
        func file() throws -> URL {
            guard let u = findModelFile(textEncodersDir, name) else {
                throw NodeError("Text encoder not found: \(name)")
            }
            return u
        }
        switch type {
        case "qwen21":
            te = .qwen21(weights: try qwen21TextEncoderURL(name), tokenizerDir: qwen21Tokenizer)
        case "qwen_image":  // ComfyUI: Qwen Image 2.1 uses the Qwen3-VL 8B encoder with this type
            let u = try file()
            guard (safetensorsHeaderString(u) ?? "").contains("layers.35.") && !(safetensorsHeaderString(u) ?? "").contains("[3584,") else {
                throw NodeError("The older Qwen Image text encoder (Qwen2.5-VL) is unsupported. For Qwen Image 2.1 select qwen3vl_8b.")
            }
            te = .qwen21(weights: u, tokenizerDir: qwen21Tokenizer)
        case "moss_image":
            te = .moss(weights: try file(), tokenizer: mossTokenizer)
        case "flux2":  // FLUX.2 [klein]: Qwen3-4B / 8B (FLUX.2 [dev] uses Mistral 3 Small, not supported yet)
            let u = try file()
            if (safetensorsHeaderString(u) ?? "").contains("mistral") || name.lowercased().contains("mistral") {
                throw NodeError("FLUX.2 [dev] with Mistral is unsupported. Use FLUX.2 [klein] with Qwen3.")
            }
            te = .flux2(weights: u, tokenizerDir: qwen21Tokenizer)
        case "flux3":
            let u = try file()
            guard Krea2Transformer.isTextEncoder(u) else {
                throw NodeError("FLUX 3 requires a Qwen3-VL-4B text encoder: \(name)")
            }
            te = .flux3(weights: u, tokenizerDir: qwen21Tokenizer)
        case "krea2":  // Krea 2: Qwen3-VL-4B (text part)
            let u = try file()
            guard Krea2Transformer.isTextEncoder(u) else {
                throw NodeError("Krea 2 requires a Qwen3-VL-4B text encoder (e.g. qwen3vl_4b_fp8_scaled): \(name)")
            }
            te = .krea2(weights: u, tokenizerDir: qwen21Tokenizer)
        case "ideogram4":  // Ideogram 4 / 4.6: Qwen3-VL-8B (text part), 13 hidden-state taps
            let u = try file()
            let h = safetensorsHeaderString(u) ?? ""
            guard h.contains("layers.35."), h.range(of: "embed_tokens\\.weight\":\\{[^}]*,\\s*4096\\]", options: .regularExpression) != nil else {
                throw NodeError("Ideogram 4.6 requires a Qwen3-VL-8B text encoder (qwen3vl_8b_bf16 or qwen3vl_8b_int8_convrot): \(name)")
            }
            te = .ideogram4(weights: u, tokenizerDir: qwen21Tokenizer)
        case "minimax":  // MiniMax H3 Image: Qwen3-VL-32B up to layer 50, streamed from disk
            let u = try file()
            guard MiniMaxH3TextEncoder.isMiniMaxH3(u) else {
                throw NodeError("MiniMax H3 Image requires qwen3vl_32b_minimax_h3_int8_convrot: \(name)")
            }
            te = .minimaxH3(weights: u, tokenizerDir: qwen21Tokenizer)
        case "lumina2", "z_image":  // Z-Image: Qwen3-4B (SDMLX calls the type z_image)
            te = .zimage(weights: try file(), tokenizerDir: qwen21Tokenizer)
        default:
            throw NodeError("Unsupported CLIP type \(type). Choose lumina2 for Z-Image, qwen_image for Qwen 2.1, moss_image, flux2, flux3, krea2, ideogram4 or minimax.")
        }
        te.cacheKey = key
        te.weightsURL = findModelFile(textEncodersDir, name)
        loadedText = (key, te)
        return te
    }

    /// ComfyUI's models folder (parent of models/SDMLX): text_encoders, vae, diffusion_models.
    var modelsRoot: URL { sdmlxModels.deletingLastPathComponent() }
    var diffusionModelsDir: URL { modelsRoot.appending(path: "diffusion_models") }
    /// Qwen3.5 tokenizer shipped with ComfyUI-S (Resources/moss next to Resources/sdxl).
    var mossTokenizer: URL { configDir.deletingLastPathComponent().appending(path: "moss/tokenizer.json") }
    /// Qwen2.5/Qwen3-VL tokenizer (vocab.json, merges.txt) for Qwen Image 2.1.
    var qwen21Tokenizer: URL { configDir.deletingLastPathComponent().appending(path: "qwen21/tokenizer") }
    var textEncodersDir: URL { modelsRoot.appending(path: "text_encoders") }
    var vaeDir: URL { modelsRoot.appending(path: "vae") }

    init(sdmlxModels: URL, lorasDir: URL, checkpointsDir: URL, configDir: URL, frontendDir: URL, dataDir: URL, inputDir: URL? = nil, outputDir: URL? = nil) {
        self.customOutput = outputDir
        self.sdmlxModels = sdmlxModels
        self.lorasDir = lorasDir
        self.checkpointsDir = checkpointsDir
        self.configDir = configDir
        self.frontendDir = frontendDir
        self.dataDir = dataDir
        self.customInput = inputDir
        for d in [self.outputDir, self.inputDir, tempDir, userDir, workflowsDir] {
            try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        }
        // A restart just to move the store or clear one category should preserve all other categories.
        if AppDataPaths.server != nil, ProcessInfo.processInfo.environment["COMFYSWIFT_KEEP_TEMP"] == "1" { return }
        for dir in [tempDir, AppDataPaths.server?.video].compactMap({ $0 }) {
            if let items = try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) {
                for i in items { try? FileManager.default.removeItem(at: i) }
            }
        }
    }

    /// SDXL packages below the SDMLX model folder, as relative paths (like SDMLX shows them).
    func sdxlPackages() -> [String] {
        var result: [String] = []
        let fm = FileManager.default
        for root in sdmlxRoots {
            guard let e = fm.enumerator(at: root, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]) else { continue }
            let base = root.standardizedFileURL.path + "/"
            for case let url as URL in e where url.pathExtension == "sdmlx" {
                e.skipDescendants()
                let rel = String(url.standardizedFileURL.path.dropFirst(base.count))
                if !result.contains(rel), SDXLModel.isSDXLPackage(url) { result.append(rel) }
            }
        }
        return result.sorted { $0.lowercased() < $1.lowercased() }
    }

    /// MOSS Image packages below the SDMLX model folder (relative paths).
    func mossPackages() -> [String] {
        var result: [String] = []
        for root in sdmlxRoots {
        guard let e = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else { continue }
        let base = root.standardizedFileURL.path + "/"
        for case let url as URL in e where url.pathExtension == "sdmlx" {
            e.skipDescendants()
            let rel = String(url.standardizedFileURL.path.dropFirst(base.count))
            if !result.contains(rel), MossModel.isMossPackage(url) { result.append(rel) }
        }
        }
        return result.sorted { $0.lowercased() < $1.lowercased() }
    }

    /// Qwen Image 2.1 packages (manifest base_model_family qwen21).
    func qwen21Packages() -> [String] {
        var result: [String] = []
        for root in sdmlxRoots {
        guard let e = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else { continue }
        let base = root.standardizedFileURL.path + "/"
        for case let url as URL in e where url.pathExtension == "sdmlx" {
            e.skipDescendants()
            let rel = String(url.standardizedFileURL.path.dropFirst(base.count))
            if !result.contains(rel), Self.manifestFamily(url) == "qwen21" { result.append(rel) }
        }
        }
        return result.sorted { $0.lowercased() < $1.lowercased() }
    }

    /// FLUX.2 [klein] packages (manifest model_family flux2-klein).
    func flux2Packages() -> [String] {
        var result: [String] = []
        for root in sdmlxRoots {
        guard let e = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else { continue }
        let base = root.standardizedFileURL.path + "/"
        for case let url as URL in e where url.pathExtension == "sdmlx" {
            e.skipDescendants()
            let rel = String(url.standardizedFileURL.path.dropFirst(base.count))
            if !result.contains(rel), Self.manifest(url)?["model_family"] as? String == "flux2-klein" { result.append(rel) }
        }
        }
        return result.sorted { $0.lowercased() < $1.lowercased() }
    }

    static func manifest(_ url: URL) -> [String: Any]? {
        guard let d = try? Data(contentsOf: url.appending(path: "manifest.json")) else { return nil }
        return try? JSONSerialization.jsonObject(with: d) as? [String: Any]
    }

    static func manifestFamily(_ url: URL) -> String? {
        guard let d = try? Data(contentsOf: url.appending(path: "manifest.json")),
              let m = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return nil }
        return m["base_model_family"] as? String
    }

    /// Model family of a single transformer file (nil: not one this version can load as an image model).
    /// Remembered per file (path, size, date), because reading the header of every model on a hard disk takes seconds.
    private func headerKey(_ url: URL) -> String {
        let real = url.resolvingSymlinksInPath()
        let a = try? FileManager.default.attributesOfItem(atPath: real.path)
        return "\(real.path)|\(a?[.size] ?? 0)|\((a?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0)"
    }

    private var partCache: [String: ModelPart?] = [:]
    func partKind(_ url: URL) -> ModelPart? {
        let key = headerKey(url)
        familyLock.lock(); defer { familyLock.unlock() }
        if let part = partCache[key] { return part }
        let part = ModelPart.identify(url)
        partCache[key] = .some(part)
        return part
    }

    func flowFamily(_ url: URL) -> String? {
        let key = headerKey(url)
        familyLock.lock(); defer { familyLock.unlock() }
        if let f = familyCache[key] { return f }
        let f = readFlowFamily(url)
        familyCache[key] = .some(f)
        return f
    }

    private func readFlowFamily(_ url: URL) -> String? {
        if MiniMaxH3Transformer.isMiniMaxH3(url) { return "minimax_h3" }
        if Ideogram4Transformer.isIdeogram4(url) { return "ideogram4" }
        if Krea2Transformer.isKrea2(url) { return "krea2" }
        if Flux3Model.distilledPrecision(url) != nil { return "flux3" }
        if Flux2Transformer.isFlux2(url) { return "flux2" }
        if ZImageTransformer.isZImage(url) { return "zimage" }
        if Qwen21Transformer.isQwen21(url) { return "qwen21" }
        let h = safetensorsHeaderString(url) ?? ""
        return h.contains("final_norm_video.weight") && h.contains("layers.41.proj.qkv.weight") ? "moss" : nil
    }

    /// The image models in diffusion_models that load directly, without an SDMLX package (any precision).
    func flowDiffusionModels() -> [String] {
        files(below: diffusionModelsDir, extensions: ["safetensors", "gguf"]).filter { f in
            guard let u = modelURL(diffusionModelsDir, f), let family = flowFamily(u) else { return false }
            // FLUX.2 [dev] needs the Mistral text encoder, which is not supported yet
            return family != "flux2" || flux2TextWidth(u) != 15360
        }
    }

    /// Width of the text input: 7680 = [klein] 4B (Qwen3-4B), 12288 = [klein] 9B (Qwen3-8B), 15360 = [dev].
    func flux2TextWidth(_ url: URL) -> Int? {
        if GGUFFile.isGGUF(url) { return (try? GGUFFile(url: url))?.tensor("txt_in.weight")?.shape.last }
        guard let h = try? BlockStream(url: url) else { return nil }
        return ["", "model.diffusion_model.", "diffusion_model."].compactMap { h.shape($0 + "txt_in.weight")?.last }.first
    }

    private func makeFlow(_ family: String, _ url: URL, textEncoder: URL?, vae: URL?) throws -> FlowImageModel {
        switch family {
        case "krea2": return try Krea2Model(transformer: url, textEncoder: textEncoder, vae: vae, tokenizerDir: qwen21Tokenizer)
        case "minimax_h3": return try MiniMaxH3Model(transformer: url, textEncoder: textEncoder, vae: vae, tokenizerDir: qwen21Tokenizer)
        case "ideogram4": return try Ideogram4Model(transformer: url, textEncoder: textEncoder, vae: vae, tokenizerDir: qwen21Tokenizer)
        case "flux3": return Flux3Model(transformer: url, textEncoder: textEncoder, vae: vae, tokenizerDir: qwen21Tokenizer)
        case "flux2": return try Flux2Model(transformer: url, textEncoder: textEncoder, vae: vae, tokenizerDir: qwen21Tokenizer)
        case "zimage": return try ZImageModel(transformer: url, textEncoder: textEncoder, vae: vae, tokenizerDir: qwen21Tokenizer)
        case "qwen21": return try Qwen21Model(transformer: url, textEncoder: textEncoder, vae: vae, tokenizerDir: qwen21Tokenizer)
        default: return try MossModel(transformer: url, textEncoder: textEncoder, vae: vae, tokenizer: mossTokenizer)
        }
    }

    func zimageTextEncoderURL() throws -> URL {
        if let file = resolvePart(.qwen4) { return file.url }
        throw NodeError("Z-Image requires qwen_3_4b.safetensors (BF16) or a Qwen3-4B GGUF in models/text_encoders.")
    }

    func fluxVAEURL() throws -> URL {
        if let file = resolvePart(.flux) { return file.url }
        throw NodeError("Z-Image requires the FLUX VAE ae.safetensors in models/vae.")
    }

    typealias QwenFolders = [String: (rel: String, url: URL)]

    /// Text encoder files (relative to text_encoders), for the CLIP loader.
    /// Model folders (.sdmlx text encoder containers, Qwen3.5 vision models) appear as one entry, not as their shards.
    func textEncoderFiles() -> [String] { textEncoderFiles(folders: qwen35Models()) }

    func textEncoderFiles(folders: QwenFolders) -> [String] {
        let inside = Set(folders.values.map(\.rel))
        let plain = files(below: textEncodersDir, extensions: ["safetensors", "gguf"]).filter { f in
            !f.split(separator: "/").dropLast().contains { $0.hasSuffix(".sdmlx") }
                && !inside.contains { f.hasPrefix($0 + "/") }
        }
        return plain + folders.keys.sorted()
    }

    /// Qwen3.5 / Qwen3.8 / Qwen4 vision language models below text_encoders, labelled like the SDMLX menu
    /// (qwen35_local.py): "Qwen3.5-9B PE / …", "Qwen3.5-4B PE / …", "Qwen3.8-27B / …".
    func qwen35Models() -> QwenFolders {
        var out: QwenFolders = [:]
        let fm = FileManager.default
        for root0 in equivalents(textEncodersDir) {
            let root = root0.resolvingSymlinksInPath()
            guard let e = fm.enumerator(at: root, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]) else { continue }
            let base = root.standardizedFileURL.path + "/"
            for case let url as URL in e where (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
                let cfg = url.appending(path: "config.json")
                guard let d = try? Data(contentsOf: cfg), let j = parseJSON(d) as? JSON else { continue }
                e.skipDescendants()
                let type = j["model_type"] as? String
                guard type == "qwen3_5" || type == "qwen4_moe" else { continue }
                let hidden = (j["text_config"] as? JSON)?["hidden_size"] as? Int
                let prefix = type == "qwen4_moe" ? "Qwen4-35B / " : hidden == 2560 ? "Qwen3.5-4B PE / " : hidden == 5120 ? "Qwen3.8-27B / " : "Qwen3.5-9B PE / "
                let rel = String(url.standardizedFileURL.path.dropFirst(base.count))
                if out[prefix + rel] == nil { out[prefix + rel] = (rel, url) }
            }
        }
        return out
    }

    func qwen21TextEncoderURL(_ name: String? = nil) throws -> URL {
        if let name, !name.hasPrefix("Qwen Image 2.1 /") {
            guard let u = modelURL(textEncodersDir, name), FileManager.default.fileExists(atPath: u.path) else {
                throw NodeError("Text encoder not found: \(name)")
            }
            return u
        }
        if let file = resolvePart(.vl8) { return file.url }
        throw NodeError("Qwen 2.1 requires qwen3vl_8b_bf16.safetensors in models/text_encoders.")
    }

    func qwen21VAEURL() throws -> URL {
        if let file = resolvePart(.qwen21) { return file.url }
        throw NodeError("Qwen 2.1 requires qwen_image_2.1_vae_bf16.safetensors in models/vae.")
    }

    private let familyLock = NSLock()
    private var familyCache: [String: String?] = [:]
    private var loadedVAE: (name: String, vae: StandaloneFlowVAE)?

    /// VAELoader for the flow families (FLUX.1 / FLUX.2 small / Qwen 2.1 VAE).
    func loadFlowVAE(_ name: String) throws -> StandaloneFlowVAE {
        if let v = loadedVAE, v.name == name { return v.vae }
        guard let u = findModelFile(vaeDir, name) else {
            throw NodeError("VAE not found: \(name)")
        }
        let v = try StandaloneFlowVAE.load(u)
        loadedVAE = (name, v)
        return v
    }

    /// Model files for UNETLoader / UnetLoaderGGUF (diffusion_models and unet, relative paths).
    func unetFiles() -> [String] {
        var seen = Set<String>(), out: [String] = []
        for dir in [diffusionModelsDir, modelsRoot.appending(path: "unet")] {
            for f in files(below: dir, extensions: ["safetensors", "gguf", "sft"]) where seen.insert(f).inserted { out.append(f) }
        }
        return out.sorted { $0.lowercased() < $1.lowercased() }
    }

    func unetURL(_ name: String) -> URL? {
        let dirs = [diffusionModelsDir, modelsRoot.appending(path: "unet")]
        for dir in dirs { if let u = modelURL(dir, name) { return u } }
        if case .found(let file) = ModelPath.match(name, in: unetFiles()) {
            for dir in dirs { if let u = modelURL(dir, file) { return u } }
        }
        return nil
    }

    /// The file at `name` below `dir`, or else a file with the same name in a subfolder (workflows from other
    /// machines often name models without the subfolder they live in here).
    func findModelFile(_ dir: URL, _ name: String) -> URL? {
        if let u = modelURL(dir, name) { return u }
        let ext = (name as NSString).pathExtension.lowercased()
        if case .found(let file) = ModelPath.match(name, in: files(below: dir, extensions: [ext])) {
            return modelURL(dir, file)
        }
        return nil
    }

    /// UNETLoader: the transformer alone (text encoder and VAE come from CLIPLoader / VAELoader).
    func loadUNet(_ name: String) throws -> FlowImageModel {
        let key = "unet:" + name
        if let l = loadedFlow, l.name == key {
            reserveFlowMemory(l.model)
            log("  Reusing loaded model · \(l.model.displayName)")
            return l.model
        }
        log("  Loading UNet…")
        guard let url = unetURL(name) else { throw NodeError("Model not found: \(name)") }
        loaded = nil; loadedFlow = nil; loadedLTX = nil; AneLinearCache.clear()
        releaseGenerators()
        Memory.clearCache()
        let policy = memoryPolicy()
        let t0 = Date()
        guard let family = flowFamily(url) else {
            throw NodeError("Unrecognized model. Supported families include Z-Image, Qwen Image 2.1, MOSS, FLUX.2 [klein], FLUX 3 Klein Distilled (BF16 or INT8 ConvRot), Krea 2, Ideogram 4.6 and MiniMax H3 Image. Selected: \(name)")
        }
        let model = try makeFlow(family, url, textEncoder: nil, vae: nil)
        model.policy = policy
        log("Loaded \(key) in \(String(format: "%.1f", Date().timeIntervalSince(t0))) s, memory mode \(policy.name)")
        reserveFlowMemory(model)
        loadedFlow = (key, model)
        return model
    }

    /// Keys: "moss:<package>", "qwen21:<package>", "flux2:<package>", "container:<container>", "file:<file below diffusion_models>".
    func loadFlow(_ key: String) throws -> FlowImageModel {
        let policy = memoryPolicy()
        if let l = loadedFlow, l.name == key {
            reserveFlowMemory(l.model)
            l.model.policy = policy
            log("  Reusing loaded model · \(l.model.displayName)")
            return l.model
        }
        loaded = nil; loadedFlow = nil; loadedLTX = nil; AneLinearCache.clear()
        releaseGenerators()
        Memory.clearCache()
        let t0 = Date()
        let model: FlowImageModel
        log("  Loading model…")
        if key.hasPrefix("file:") {
            let name = String(key.dropFirst(5))
            guard let u = modelURL(diffusionModelsDir, name), let family = flowFamily(u) else { throw NodeError("Model missing or unrecognized: \(name)") }
            let parts = flowParts(family, u)
            if parts.textEncoder == nil { log("  No matching text encoder found. Connect CLIP Loader.") }
            if parts.vae == nil { log("  No matching VAE found. Connect VAE Loader.") }
            model = try makeFlow(family, u, textEncoder: parts.textEncoder, vae: parts.vae)
        } else if key.hasPrefix("container:") {
            let c = try container(String(key.dropFirst(10)))
            guard let u = c.part("model"), let family = flowFamily(u) else { throw NodeError("Unrecognized model in container: \(key.dropFirst(10))") }
            let found = flowParts(family, u, bundled: c)
            model = try makeFlow(family, u, textEncoder: found.textEncoder, vae: found.vae)
        } else if key.hasPrefix("moss:") {
            let name = String(key.dropFirst(5))
            guard let u = sdmlxPackageURL(name), MossModel.isMossPackage(u) else { throw NodeError("MOSS package not found: \(name)") }
            let (transformer, te, vae) = try MossModel.packageParts(u, modelsRoot: modelsRoot)
            let parts = flowParts("moss", transformer)
            model = try MossModel(transformer: transformer, textEncoder: partKind(te) == .moss ? te : parts.textEncoder,
                                  vae: [.small, .flux2].contains(partKind(vae)) ? vae : parts.vae, tokenizer: mossTokenizer)
        } else if key.hasPrefix("qwen21:") {
            let name = String(key.dropFirst(7))
            guard let u = sdmlxPackageURL(name), Self.manifestFamily(u) == "qwen21",
                  let path = (Self.manifest(u)?["transformer_checkpoint"] as? [String: Any])?["path"] as? String
            else { throw NodeError("Qwen 2.1 package not found: \(name)") }
            let transformer = u.appending(path: path)
            model = try Qwen21Model(transformer: transformer, textEncoder: try qwen21TextEncoderURL(), vae: try qwen21VAEURL(),
                                    tokenizerDir: qwen21Tokenizer)
        } else if key.hasPrefix("flux2:") {
            let name = String(key.dropFirst(6))
            guard let u = sdmlxPackageURL(name), let m = Self.manifest(u), let comps = m["components"] as? [String: Any] else {
                throw NodeError("FLUX.2 package not found: \(name)")
            }
            func component(_ k: String) -> URL? {
                guard let c = comps[k] as? [String: Any], let p = (c["source"] as? String) ?? (c["path"] as? String) else { return nil }
                let url = p.hasPrefix("/") ? URL(fileURLWithPath: p) : u.appending(path: p)
                return FileManager.default.fileExists(atPath: url.path) ? url : nil
            }
            guard let t = (comps["transformer"] as? [String: Any])?["path"] as? String else { throw NodeError("FLUX.2 package has no transformer: \(name)") }
            let transformer = t.hasPrefix("/") ? URL(fileURLWithPath: t) : u.appending(path: t)
            let parts = flowParts("flux2", transformer)
            model = try Flux2Model(transformer: transformer, textEncoder: component("text_encoder") ?? parts.textEncoder,
                                   vae: component("vae") ?? parts.vae, tokenizerDir: qwen21Tokenizer)
        } else {
            throw NodeError("Unknown model: \(key)")
        }
        model.policy = policy
        log("Loaded \(key) in \(String(format: "%.1f", Date().timeIntervalSince(t0))) s, memory mode \(policy.name)")
        reserveFlowMemory(model)
        loadedFlow = (key, model)
        return model
    }

    /// SDXL single-file checkpoints below the checkpoints folder, as relative paths (ComfyUI style).
    func sdxlCheckpoints() -> [String] {
        files(below: checkpointsDir, extensions: ["safetensors"]).filter {
            isSDXLCheckpoint((modelURL(checkpointsDir, $0) ?? checkpointsDir.appending(path: $0)))
        }
    }

    /// LoRA files below the loras folder, as relative paths (ComfyUI style).
    func loras() -> [String] {
        files(below: lorasDir, extensions: ["safetensors"])
    }

    func files(below root: URL, extensions: Set<String>) -> [String] {
        var result: [String] = []
        var seen = Set<String>()
        for dir0 in equivalents(root) {
            // a symlinked folder (e.g. ~/ComfyUI-Shared/input -> another volume) is enumerated at its target
            let dir = dir0.resolvingSymlinksInPath()
            guard let e = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else { continue }
            let base = dir.standardizedFileURL.path + "/"
            for case let url as URL in e where extensions.contains(url.pathExtension.lowercased()) {
                let rel = String(url.standardizedFileURL.path.dropFirst(base.count))
                if seen.insert(rel).inserted { result.append(rel) }
            }
        }
        return result.sorted { $0.lowercased() < $1.lowercased() }
    }

    static let speedPatchLabels = [
        "dmd2_sdxl_4step_lora_fp16.sdmlxpatch": "DMD2 / 4-step fp16",
        "dmd2-lighting8step_cfg1.5.sdmlxpatch": "DMD2 / Lightning 8-step CFG 1.5",
        "sdxl_lightning_4step_lora.sdmlxpatch": "Lightning / 4-step",
        "sdxl_lightning_8step_lora.sdmlxpatch": "Lightning / 8-step",
        "lcm-lora-sdxl.sdmlxpatch": "LCM / SDXL",
        "Hyper-SDXL-8steps-CFG-lora.sdmlxpatch": "Hyper-SD / 8-step CFG",
        "Hyper-SDXL-12steps-CFG-lora.sdmlxpatch": "Hyper-SD / 12-step CFG",
    ]

    /// Sampler settings of the SDMLX Suite (nodes.py SUPPORTED_SPEED_LORA_PATCHES), by package name.
    /// Used only when a package's manifest has no recommendations (e.g. Lightning 4-step, Hyper-SD 8-step).
    static let speedPatchFallbackPresets: [String: JSON] = [
        "dmd2_sdxl_4step_lora_fp16.sdmlxpatch": ["steps": 4, "cfg": 1.0, "sampler_name": "lcm", "scheduler": "normal", "force_no_cfg": true, "strength": 1.0],
        "dmd2-lighting8step_cfg1.5.sdmlxpatch": ["steps": 8, "cfg": 1.5, "sampler_name": "lcm", "scheduler": "normal", "force_no_cfg": false, "strength": 1.0],
        "sdxl_lightning_4step_lora.sdmlxpatch": ["steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "sgm_uniform", "force_no_cfg": true, "strength": 1.0],
        "sdxl_lightning_8step_lora.sdmlxpatch": ["steps": 8, "cfg": 1.0, "sampler_name": "lcm", "scheduler": "normal", "force_no_cfg": true, "strength": 1.0],
        "lcm-lora-sdxl.sdmlxpatch": ["steps": 8, "cfg": 1.0, "sampler_name": "lcm", "scheduler": "normal", "force_no_cfg": true, "strength": 1.0],
        "Hyper-SDXL-8steps-CFG-lora.sdmlxpatch": ["steps": 8, "cfg": 5.0, "sampler_name": "lcm", "scheduler": "normal", "force_no_cfg": false, "strength": 1.0],
        "Hyper-SDXL-12steps-CFG-lora.sdmlxpatch": ["steps": 12, "cfg": 7.5, "sampler_name": "lcm", "scheduler": "normal", "force_no_cfg": false, "strength": 1.0],
    ]

    /// Recommended sampler settings of each installed patch (from its manifest), keyed by label.
    func speedPatchPresets() -> [String: JSON] {
        var out: [String: JSON] = [:]
        let allowed: Set<String> = ["steps", "cfg", "sampler_name", "scheduler", "force_no_cfg", "denoise"]
        for (label, url) in speedPatches() {
            let m = (try? Data(contentsOf: url.appending(path: "manifest.json"))).flatMap { parseJSON($0) as? JSON }
            // manifest values win; the Suite's table only fills in for packages without recommendations
            var rec = (m?["recommendations"] as? JSON) ?? [:]
            if rec.isEmpty, let fallback = Self.speedPatchFallbackPresets[url.lastPathComponent] { rec = fallback }
            guard !rec.isEmpty else { continue }
            var p = rec.filter { allowed.contains($0.key) }
            // the patch manifests call the sampler "sampler"; the node field is sampler_name
            if p["sampler_name"] == nil, let s = rec["sampler"] { p["sampler_name"] = s }
            if let s = rec["strength"] { p["patch_strength"] = s }
            if !p.isEmpty { out[label] = p }
        }
        let flow = flowSpeedPatches()
        for p in Self.mossSpeedPatches where !p.preset.isEmpty && flow[p.label] != nil { out[p.label] = p.preset }
        // Qwen 2.1: steps that match the patch's own sigma curve, CFG 1 (as in the Suite); everything stays editable.
        // No denoise here: the Inpaint Detailer and Hires Fix keep their own denoise.
        for p in Self.qwen21Profiles where flow[p.label] != nil {
            if let steps = p.steps { out[p.label] = ["steps": steps, "cfg": 1.0, "patch_strength": 1.0] }
        }
        return out
    }

    /// Installed SDXL acceleration patches: label shown in SDMLX -> package folder.
    /// AccelerationPatches folders of every SDMLX root (Comfy Desktop's shared folder nests one more level)
    var accelerationPatchDirs: [URL] {
        sdmlxRoots.flatMap { r -> [URL] in
            let a = r.appending(path: "AccelerationPatches")
            return [a, a.appending(path: "AccelerationPatches")]
        }
    }

    func speedPatches() -> [String: URL] {
        var out: [String: URL] = [:]
        for root in accelerationPatchDirs {
            for url in (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
            where url.pathExtension == "sdmlxpatch" {
                guard let d = try? Data(contentsOf: url.appending(path: "manifest.json")),
                      let m = parseJSON(d) as? JSON, m["format"] as? String == "sdmlx-acceleration-patch-v1",
                      (m["base_model_family"] as? String)?.lowercased() == "sdxl" else { continue }
                let label = Self.speedPatchLabels[url.lastPathComponent] ?? url.lastPathComponent
                if out[label] == nil { out[label] = url }
            }
        }
        return out
    }

    /// Speed patches of the flow families (SDMLX qwen21_speed_patches.py / moss_speed_patch.py): a distilled LoRA plus,
    /// for the student profiles, a fixed step count and sigma schedule.
    struct FlowSpeedPatch {
        let family: String
        let lora: URL
        let schedule: String  // comfy_simple (normal LoRA), custom_dynamic, custom_fixed, viggle_6step, viggle_9step, pruna_8step
        let steps: Int?
        let sigmas: [Float]
    }
    static let qwen21Assets: [String: (file: String, sigmas: [Float])] = [
        "lightx2v-lightning-4step": ("Qwen-Image-2.1-lightx2v-lightning-4step", [1, 0.75, 0.5, 0.25]),
        "pruna-v0.2-6step": ("Qwen-Image-2.1-pruna-v0.2-6step", [1, 0.925, 0.85, 0.625, 0.375, 0.125]),
        "pruna-v0.2-6step-upsampled": ("Qwen-Image-2.1-pruna-v0.2-6step-upsampled", [1, 0.925, 0.85, 0.625, 0.375, 0.125]),
        "qwen-turbo-r128": ("Qwen-Image-2.1-qwen-turbo-r128", [1, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]),
    ]
    /// The three profiles of SDMLX Suite 0.3 plus LightX2V (Viggle, Pruna v0.1 and the "standard" entries were dropped).
    /// Choosing one only sets a preset; with other step counts the patch runs as a plain LoRA (see flow sampler).
    static let qwen21Profiles: [(label: String, asset: String, schedule: String, steps: Int?)] = [
        // kept in the app although Suite 0.3 dropped it: Chris uses it (8.12.2026)
        ("Qwen Image 2.1 / LightX2V Lightning / 4-step", "lightx2v-lightning-4step", "custom_dynamic", 4),
        ("Qwen Image 2.1 / Pruna v0.2 / 6-step", "pruna-v0.2-6step", "custom_dynamic", 6),
        ("Qwen Image 2.1 / Pruna v0.2 upsampled / 6-step", "pruna-v0.2-6step-upsampled", "custom_dynamic", 6),
        ("Qwen Image 2.1 / Qwen Turbo r128 / 8-step", "qwen-turbo-r128", "custom_fixed", 8),
    ]
    static let mossSpeedPatch = "MOSS Image SFT / Lvladikov Distill (4-step)"
    static let mossSpeedPatch12 = "MOSS Image SFT / Turbo Distill v9 (12-step)"
    /// MOSS speed patches: label, LoRA file (searched in "moss turbo/" first, then anywhere below loras)
    /// and the sampler settings the KSampler takes over when the patch is chosen
    static let mossSpeedPatches: [(label: String, file: String, preset: JSON)] = [
        ("MOSS Image SFT / DMD Latest (8-step)", MossSpeedCache.latest,
         ["steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "moss", "patch_strength": 1.0]),
        (mossSpeedPatch, "moss_sft_4step_rank_64_lora_comfyui.safetensors",
         ["steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "moss", "patch_strength": 1.0]),
        (mossSpeedPatch12, "12_step_turbo_moss_1024_distill_v9_r64_step2500.safetensors",
         ["steps": 12, "sampler_name": "euler_ancestral", "scheduler": "sgm_uniform"]),
    ]

    /// installed flow speed patches by label
    func flowSpeedPatches() -> [String: FlowSpeedPatch] {
        var out: [String: FlowSpeedPatch] = [:]
        let fm = FileManager.default
        func qwenFile(_ asset: String) -> URL? {
            guard let a = Self.qwen21Assets[asset] else { return nil }
            for d in accelerationPatchDirs {
                let f = d.appending(path: a.file + ".sdmlxpatch").appending(path: "patch.safetensors")
                if fm.fileExists(atPath: f.path) { return f }
            }
            return nil
        }
        for p in Self.qwen21Profiles {
            guard let f = qwenFile(p.asset) else { continue }
            out[p.label] = FlowSpeedPatch(family: "qwen21", lora: f, schedule: p.schedule, steps: p.steps,
                                          sigmas: Self.qwen21Assets[p.asset]?.sigmas ?? [])
        }
        let all = loras()
        for p in Self.mossSpeedPatches {
            if let name = all.first(where: { $0 == "moss turbo/" + p.file }) ?? all.first(where: { ($0 as NSString).lastPathComponent == p.file }),
               let url = modelURL(lorasDir, name) {
                out[p.label] = FlowSpeedPatch(family: "moss-image", lora: url, schedule: "comfy_simple", steps: nil, sigmas: [])
            }
        }
        return out
    }

    func loadModel(_ name: String) throws -> SDXLModel {
        reserveImageMemory(16_000_000_000)
        // COMFY_SWIFT_MEMORY_ASSIST overrides the node setting (for tests: auto, balanced, low_memory, ...)
        let policy = memoryPolicy()
        if let l = loaded, l.name == name {
            log("  Reusing loaded model · SDXL")
            if l.model.policy != policy {
                l.model.policy = policy
                log("Memory mode: \(policy.name)")
            }
            return l.model
        }
        log("  Loading SDXL…")
        let url: URL
        if name.hasPrefix("checkpoint:") {
            guard let u = modelURL(checkpointsDir, String(name.dropFirst(11))), isSDXLCheckpoint(u) else {
                throw NodeError("Missing or invalid SDXL checkpoint: \(name.dropFirst(11))")
            }
            url = u
        } else {
            guard let u = sdmlxPackageURL(name), SDXLModel.isSDXLPackage(u) else {
                throw NodeError("Missing or invalid SDXL package: \(name)")
            }
            url = u
        }
        loaded = nil; loadedFlow = nil; loadedLTX = nil; AneLinearCache.clear()  // free the previous model first
        releaseGenerators()
        Memory.clearCache()
        let t0 = Date()
        let m = try SDXLModel(packageURL: url, configDir: configDir)
        log("Loaded \(name) in \(String(format: "%.1f", Date().timeIntervalSince(t0))) s")
        m.policy = policy
        log("Memory mode: \(policy.name)")
        loaded = (name, m)
        return m
    }

    /// Writes PNGs with the ComfyUI counter scheme (prefix_00001_.png) with optional generation metadata.
    func save(_ images: SDXLImages, prefix rawPrefix: String, kind: String, ctx: NodeContext) throws -> [JSON] {
        let root = kind == "temp" ? tempDir : outputDir
        var prefix = rawPrefix.isEmpty ? "ComfyUI" : rawPrefix
        let df = DateFormatter()
        df.dateFormat = "yyyy-MM-dd"
        prefix = prefix.replacingOccurrences(of: "%date%", with: df.string(from: Date()))
        let parts = prefix.split(separator: "/", omittingEmptySubsequences: true).map(String.init)
        let base = parts.last ?? "ComfyUI"
        let subfolder = parts.dropLast().joined(separator: "/")
        guard let folder = safeChild(root, subfolder) else { throw NodeError("Invalid filename: \(rawPrefix)") }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)

        var counter = comfyNextCounter(folder: folder, base: base)

        let text = ctx.embedPNGMetadata ? pngMetadata(kind: kind, ctx: ctx) : [:]
        var out: [JSON] = []
        for i in 0 ..< images.count {
            let name = String(format: "%@_%05d_.png", base, counter)
            let data = try PNGWriter.png(images, index: i, text: text)
            try data.write(to: folder.appending(path: name))
            out.append(["filename": name, "subfolder": subfolder, "type": kind])
            counter += 1
        }
        return out
    }

    private func pngMetadata(kind: String, ctx: NodeContext) -> [String: String] {
        var text: [String: String] = ["prompt": String(decoding: jsonData(ctx.prompt, asciiOnly: true), as: UTF8.self)]
        if let pnginfo = ctx.extraData["extra_pnginfo"] as? JSON {
            for (k, v) in pnginfo { text[k] = String(decoding: jsonData(v, asciiOnly: true), as: UTF8.self) }
        }
        // SDMLX png_prompt: the positive prompt the sampler really used (also generated text), for the prompt browser
        if kind == "output", saveImageClasses.contains((ctx.prompt[ctx.nodeId] as? JSON)?["class_type"] as? String ?? ""),
           let used = runtimeTexts[ctx.promptId] {
            let graph = PromptImage.apiGraph(ctx.prompt)
            if let src = PromptImage.positiveSources(graph, sink: ctx.nodeId).first(where: { used[$0] != nil }), let t = used[src] {
                text["sdmlx_positive_prompt"] = String(decoding: jsonData(t, asciiOnly: true), as: UTF8.self)
            }
        }
        return text
    }
}

/// The JSON header of a .safetensors file as text (cheap: reads only the header); for GGUF the tensor names.
func safetensorsHeaderString(_ url: URL) -> String? {
    if GGUFFile.isGGUF(url) { return weightNamesText(url) }  // GGUF: tensor names, so name checks work too
    guard let h = try? FileHandle(forReadingFrom: url) else { return nil }
    defer { try? h.close() }
    guard let lenData = try? h.read(upToCount: 8), lenData.count == 8 else { return nil }
    let len = lenData.withUnsafeBytes { $0.load(as: UInt64.self) }
    guard len < 100_000_000, let header = try? h.read(upToCount: Int(len)) else { return nil }
    return String(data: header, encoding: .utf8)
}

/// ComfyUI folder_paths.get_save_image_path counter: every file "<base>_<digits>…" (any ending, any extension,
/// case-insensitive) counts, the next number is the largest + 1.
func comfyNextCounter(folder: URL, base: String) -> Int {
    var counter = 1
    let n = base.count, lower = base.lowercased()
    for f in (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? [] {
        guard f.count > n, f.prefix(n).lowercased() == lower, f.dropFirst(n).first == "_" else { continue }
        let remainder = f.dropFirst(n + 1)
        let stem = remainder.split(separator: ".", omittingEmptySubsequences: false).first ?? ""
        let digits = stem.split(separator: "_", omittingEmptySubsequences: false).first ?? ""
        if let v = Int(digits) { counter = max(counter, v + 1) }
    }
    return counter
}
