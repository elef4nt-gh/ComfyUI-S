// LTX-2.3 text/image to video+audio (distilled), following ltx_pipelines_mlx/distilled.py: Gemma prompt, 8-step x0
// Euler on joint audio+video tokens, video VAE decode, audio VAE + vocoder (48 kHz stereo).

import Foundation
import MLX

public struct LTX2Video {
    /// uint8 RGB [F, H, W, 3]
    public var frames: MLXArray
    /// stereo PCM [2, N] in [-1, 1]
    public var audio: MLXArray?
    public var fps: Double
    public var sampleRate = 48000
    public init(frames: MLXArray, audio: MLXArray?, fps: Double, sampleRate: Int = 48000) {
        self.frames = frames; self.audio = audio; self.fps = fps; self.sampleRate = sampleRate
    }
}

/// Multi-modal guidance of the dev models (ltx_core guiders.MultiModalGuider, LTX_2_3_PARAMS)
public struct LTX2Guidance {
    public var videoCFG: Float = 3, audioCFG: Float = 7
    public var stg: Float = 1, rescale: Float = 0.7, modality: Float = 3
    public var stgBlocks: Set<Int> = [28]
    public var negative = LTX2Guidance.defaultNegative
    public init(videoCFG: Float = 3, audioCFG: Float = 7, stg: Float = 1) { self.videoCFG = videoCFG; self.audioCFG = audioCFG; self.stg = stg }

    public static let defaultNegative =
        "blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, excessive noise, "
        + "grainy texture, poor lighting, flickering, motion blur, distorted proportions, unnatural skin tones, "
        + "deformed facial features, asymmetrical face, missing facial features, extra limbs, disfigured hands, "
        + "wrong hand count, artifacts around text, inconsistent perspective, camera shake, incorrect depth of "
        + "field, background too sharp, background clutter, distracting reflections, harsh shadows, inconsistent "
        + "lighting direction, color banding, cartoonish rendering, 3D CGI look, unrealistic materials, uncanny "
        + "valley effect, incorrect ethnicity, wrong gender, exaggerated expressions, wrong gaze direction, "
        + "mismatched lip sync, silent or muted audio, distorted voice, robotic voice, echo, background noise, "
        + "off-sync audio, incorrect dialogue, added dialogue, repetitive speech, jittery movement, awkward "
        + "pauses, incorrect timing, unnatural transitions, inconsistent framing, tilted camera, flat lighting, "
        + "inconsistent tone, cinematic oversaturation, stylized filters, or AI artifacts."

    /// cond + (cfg−1)(cond−uncond) + stg(cond−ptb) + (mod−1)(cond−iso), rescaled towards the std of cond
    static func combine(_ cond: MLXArray, _ uncond: MLXArray?, _ ptb: MLXArray?, _ iso: MLXArray?, cfg: Float, stg: Float, modality: Float, rescale: Float) -> MLXArray {
        var pred = cond
        if let uncond { pred = pred + (cfg - 1) * (cond - uncond) }
        if let ptb { pred = pred + stg * (cond - ptb) }
        if let iso { pred = pred + (modality - 1) * (cond - iso) }
        if rescale != 0 {
            let factor = sqrt(cond.variance()) / (sqrt(pred.variance()) + 1e-8)
            pred = pred * (rescale * factor + (1 - rescale))
        }
        return pred
    }

    /// token count dependent shifted schedule (mlx_arsenal dynamic_shift_schedule, LTX defaults)
    public static func schedule(steps: Int, tokens: Int, baseShift: Double = 0.95, maxShift: Double = 2.05, terminal: Double = 0.1) -> [Float] {
        let slope = (maxShift - baseShift) / (4096 - 1024), shift = Double(tokens) * slope + (baseShift - slope * 1024)
        var s = (0 ... steps).map { 1 - Double($0) / Double(steps) }
        s = s.map { $0 == 0 ? 0 : exp(shift) / (exp(shift) + (1 / $0 - 1)) }
        if let last = s.last(where: { $0 != 0 }) {
            let k = (1 - last) / (1 - terminal)
            if k != 0 { s = s.map { $0 == 0 ? 0 : 1 - (1 - $0) / k } }
        }
        return s.map { Float($0) }
    }
}

/// SDMLX Best-FaceID portrait conditioning: one identity portrait (optionally a second view of the same person) as clean
/// reference tokens, optional ArcFace projector tokens appended to the prompt (positive).
public struct LTX2FaceID {
    public var references: [MLXArray]  // uint8 [H, W, 3]
    public var arcface: MLXArray?      // [1, n, dim]
    public init(references: [MLXArray], arcface: MLXArray? = nil) { self.references = references; self.arcface = arcface }
}

private extension LoRAPair {
    init(_ pair: LoRAPair, multiplier: Float) {
        kind = pair.kind
        scale = pair.scale * multiplier
        outRows = pair.outRows
        place = pair.place
    }
}

public final class LTX2Model {
    public static let distilledSigmas: [Float] = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]
    public static let stage2Sigmas: [Float] = [0.909375, 0.725, 0.421875, 0.0]

    public var defaultRefineSigmas: [Float] {
        profile == "ltx25_redgraft_reference_v1" ? [0.85, 0.725, 0.4219, 0] : Self.stage2Sigmas
    }

    public let package: URL
    var gemmaDir: URL
    public var keepTextEncoder = false
    /// Standalone clients keep the previous default. The server checks its
    /// live memory policy before each job. LTX_KEEP remains a lab override.
    public var keepTransformer = ProcessInfo.processInfo.environment["LTX_KEEP"].map { $0 == "1" }
        ?? (ProcessInfo.processInfo.physicalMemory >= 100 << 30)
    /// "genau" (FP32 like the reference), "schnell" (BF16), "mixed:N" (last N blocks FP32)
    public var precision = ProcessInfo.processInfo.environment["LTX_COMPUTE"] ?? "genau" {
        didSet { transformerStore?.setPrecision(precision) }
    }
    // Least recently used first. Keep the current conditioning (including a
    // repeatedly used negative prompt) when the fifth distinct prompt arrives.
    private var promptCache: [(prompt: String, conditioning: (MLXArray, MLXArray))] = []
    private var tokenizerCache = LTXTokenizerCache()
    private var textEncoder: LTX2TextEncoder?
    private var retainedConnector: LTX2Connector?
    private var connectorBudget = 0
    private var retainEncoder = false
    private var automaticReuse = false
    private var streamedGemma: GemmaBF16Layers?
    public var streamsGemma: Bool { streamedGemma != nil }
    private let forceKeep = ProcessInfo.processInfo.environment["LTX_KEEP"].map { $0 == "1" }
    private var weightFiles: [WeightFile] = []

    private struct WeightFile: Equatable {
        let path: String
        let inode: UInt64
        let size: UInt64
        let modified: Date

        init(_ url: URL) throws {
            path = url.resolvingSymlinksInPath().path
            let a = try FileManager.default.attributesOfItem(atPath: path)
            inode = (a[.systemFileNumber] as? NSNumber)?.uint64Value ?? 0
            size = (a[.size] as? NSNumber)?.uint64Value ?? 0
            modified = a[.modificationDate] as? Date ?? .distantPast
        }
    }

    /// Called only on the executor, including for an idle memory pressure warning.
    public func releaseWeights() {
        streamedGemma = nil
        transformerStore = nil
        textEncoder = nil
        retainedConnector = nil
    }

    public static func workingReserve(pixels: Double) -> Int {
        let activations = Int(min(256e9, max(0, pixels * 96)))
        return max(32_000_000_000, 29_000_000_000 + activations)
    }

    /// Budget for the video model, working buffers and macOS first. Long clips
    /// need more space for activations and decoding than a short preview.
    public func prepareReuse(automatic: Bool, available: Int, width: Int, height: Int, frames: Int) throws {
        guard !is25 else { return }
        let files = try FileManager.default.contentsOfDirectory(at: gemmaDir, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" || $0.lastPathComponent == "config.json" }
        let sources = Set(files + [file("transformer"), file("connector")].compactMap { $0 })
        let identity = try sources.sorted { $0.path < $1.path }.map(WeightFile.init)
        if identity != weightFiles {
            releaseWeights()
            promptCache.removeAll()
            weightFiles = identity
        }
        let gb = 1_000_000_000
        // Free + inactive memory can include pages macOS just swapped out.
        // Never expand the cache into that space on a subsequent prompt.
        let ram = Int(ProcessInfo.processInfo.physicalMemory)
        let budget = min(available, ram * 3 / 5)
        let pixels = Double(width) * Double(height) * Double(frames)
        let reserve = Self.workingReserve(pixels: pixels)
        let eligible = automatic && ram >= 64 << 30
        // Text and video run in separate phases. A streamed text pass needs room
        // for the video weights, connector and one Gemma layer. Keep at least a
        // third of physical memory outside this budget, even for long clips.
        let streamedBudget = min(available, ram * 2 / 3)
        let fullEncoderFits = budget >= reserve + 36 * gb
        if eligible, !fullEncoderFits, forceKeep == nil, streamedBudget >= max(reserve, 36 * gb) {
            if streamedGemma == nil {
                streamedGemma = try GemmaBF16Layers(files: files.filter { $0.pathExtension == "safetensors" })
            }
        } else {
            streamedGemma = nil
        }
        automaticReuse = eligible && (budget >= reserve || streamsGemma)
        // The extra headroom for streaming never increases the connector cache.
        connectorBudget = automaticReuse ? max(0, budget - reserve) : 0
        if let connector = retainedConnector, (connector.denseBytes ?? Int.max) > connectorBudget {
            retainedConnector = nil
        }
        // Only larger Macs can safely fit all of Gemma 3 BF16, the connector
        // and the video model at the same time.
        retainEncoder = connectorBudget >= 36 * gb
        if !retainEncoder { textEncoder = nil }
        keepTransformer = forceKeep ?? automaticReuse
        if !keepTransformer { transformerStore = nil }
    }

    public var retainedTextBytes: Int { retainedConnector?.denseBytes ?? 0 }
    public var hasTransformer: Bool { transformerStore != nil }

    private var transformerStore: LTX2Transformer?
    private var loraSpecs: [LoRASpec] = []
    private typealias AdapterData = [String: [LoRAPair]]
    private var loraData: AdapterData = [:]
    private var refineLoRAData: AdapterData?
    public private(set) var loraCounts = (applied: 0, unmatched: 0)

    /// Stage overrides share the tensors. Only the multipliers change at refinement.
    public func setLoRAs(_ specs: [LoRASpec], refineStrengths: [String: Float] = [:]) throws {
        if specs == loraSpecs && refineStrengths.isEmpty && refineLoRAData == nil { return }
        var first: AdapterData = [:], second: AdapterData = [:]
        for spec in specs {
            if let strength = refineStrengths[spec.path] {
                let unit = LoRASpec(path: spec.path, strength: 1)
                for (key, pairs) in try FlowLoRA.read(unit) {
                    if spec.strength != 0 {
                        first[key, default: []] += pairs.map { LoRAPair($0, multiplier: spec.strength) }
                    }
                    if strength != 0 {
                        second[key, default: []] += pairs.map { LoRAPair($0, multiplier: strength) }
                    }
                }
            } else if spec.strength != 0 {
                for (key, pairs) in try FlowLoRA.read(spec) {
                    first[key, default: []] += pairs
                    if !refineStrengths.isEmpty { second[key, default: []] += pairs }
                }
            }
        }
        loraSpecs = specs
        loraData = first
        refineLoRAData = refineStrengths.isEmpty ? nil : second
        if let t = transformerStore { loraCounts = t.setLoRAs(first) }
    }

    /// The "package" is a single ComfyUI checkpoint file. Like in the Suite the workflow decides how it is sampled.
    public let isCheckpoint: Bool
    /// Packages that may lend their latent upsampler (checkpoints have none)
    public var upscalerDonors: [URL] = []
    /// Single-file checkpoints: the latent upsampler file (ComfyUI latent_upscale_models)
    public var upscalerFile: URL?

    public init(package: URL, gemmaDir: URL) throws {
        isCheckpoint = LTX2Checkpoint.isCheckpoint(package)
        guard isCheckpoint || FileManager.default.fileExists(atPath: package.appending(path: "connector.safetensors").path) else {
            throw SDXLError.unsupported("Expected an LTX-2 package: \(package.lastPathComponent)")
        }
        self.package = package; self.gemmaDir = gemmaDir
    }

    func file(_ prefix: String) -> URL? {
        if isCheckpoint { return prefix.hasPrefix("spatial_upscaler") ? nil : package }
        let names = (try? FileManager.default.contentsOfDirectory(atPath: package.path)) ?? []
        return names.filter { $0.hasPrefix(prefix) && $0.hasSuffix(".safetensors") }.sorted().first.map { package.appending(path: $0) }
    }

    public var isDev: Bool { file("transformer")?.lastPathComponent.contains("dev") == true }

    /// Optional external 1.5× model. The selected scale belongs to the run,
    /// never to the retained transformer.
    public var upscaler15File: URL?

    func packagedUpscaler(_ pkg: URL, scale: LTX2Upsampler.Scale) -> URL? {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: pkg.path)) ?? []
        return names.sorted().filter { $0.hasPrefix("spatial_upscaler") && $0.hasSuffix(".safetensors") }
            .map { pkg.appending(path: $0) }.first { LTX2Upsampler.scale(of: $0) == scale }
    }

    /// Dev packages can borrow an upsampler from a sibling package.
    func donorUpscaler(_ scale: LTX2Upsampler.Scale = .x2) -> URL? {
        if scale == .x1_5, let upscaler15File { return upscaler15File }
        if isCheckpoint { return scale == .x2 ? upscalerFile : nil }
        for pkg in upscalerDonors where !Gemma4Text.isPackage(pkg) {
            if let url = packagedUpscaler(pkg, scale: scale) { return url }
        }
        let dir = package.deletingLastPathComponent()
        for name in ((try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []).sorted() where name != package.lastPathComponent {
            if let url = packagedUpscaler(dir.appending(path: name), scale: scale) { return url }
        }
        return nil
    }

    /// The latent upsampler when it lives outside of the model itself
    public var separateUpscaler: URL? { isCheckpoint || packagedUpscaler(package, scale: .x2) == nil ? donorUpscaler() : nil }

    /// Uses this Gemma directory for the next prompts (the text encoder is reloaded when it changes).
    public func withGemma(_ dir: URL) throws -> LTX2Model {
        if dir != gemmaDir {
            gemmaDir = dir
            streamedGemma = nil
            textEncoder = nil
            retainedConnector = nil
            if !is25 { promptCache.removeAll() }
        }
        return self
    }

    public static func isPackage(_ url: URL) -> Bool {
        guard let d = try? Data(contentsOf: url.appending(path: "split_model.json")),
              let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return false }
        return (j["model_version"] as? String)?.hasPrefix("2.3") == true || (j["recipe"] as? String)?.hasPrefix("ltx-2.5") == true
            || (Gemma4Text.isPackage(url) && FileManager.default.fileExists(atPath: url.appending(path: "connector.safetensors").path))
    }

    /// split_model.json "profile" (LTX-2.5 community imports, e.g. ltx25_redgraft_reference_v1)
    public var profile: String? {
        guard let d = try? Data(contentsOf: package.appending(path: "split_model.json")),
              let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return nil }
        return j["profile"] as? String
    }

    /// LTX-2.5: Gemma 4 inside the package, ancestral (SDE) Euler sampling
    public var is25: Bool { Gemma4Text.isPackage(package) }

    /// Prompt -> (video text, audio text). A guidance pair can share Gemma
    /// even when the memory policy releases it before sampling.
    public func encode(_ prompt: String, extraTokens: MLXArray? = nil) throws -> (MLXArray, MLXArray) {
        let dir = is25 ? package : gemmaDir
        let cached = try tokenizerCache.get(dir.appending(path: "tokenizer.json"))
        if cached.changed { promptCache.removeAll(); textEncoder = nil; retainedConnector = nil }
        defer {
            if !keepTextEncoder && !retainEncoder && textEncoder != nil {
                textEncoder = nil
                Memory.clearCache()
            }
        }
        if extraTokens == nil, let i = promptCache.firstIndex(where: { $0.prompt == prompt }) {
            let hit = promptCache.remove(at: i)
            promptCache.append(hit)
            return hit.conditioning
        }
        // On a cache hit a seed change can go straight to sampling. On a
        // new prompt, make room for Gemma before allocating any of its weights.
        if automaticReuse, forceKeep == nil, transformerStore != nil, textEncoder == nil {
            let available = systemAvailableMemory()
            let textReserve = retainedConnector == nil ? 12_000_000_000 : 6_000_000_000
            let canKeep = streamsGemma ? available >= textReserve : retainEncoder && available >= 38_000_000_000
            if !canKeep {
                transformerStore = nil
                Memory.clearCache()
            }
        }
        let tl = Date()
        defer { if ProcessInfo.processInfo.environment["LTX_TIMING"] != nil { print(String(format: "  encode gesamt: %.1f s", Date().timeIntervalSince(tl))) } }
        if textEncoder == nil {
            textEncoder = is25 ? try LTX2TextEncoder(ltx25Package: package, tokenizer: cached.tokenizer)
                : try LTX2TextEncoder(gemmaDir: gemmaDir, connector: isCheckpoint ? package : package.appending(path: "connector.safetensors"), tokenizer: cached.tokenizer,
                                      cachedConnector: retainedConnector, streaming: streamedGemma)
            if let connector = textEncoder?.connector, let bytes = connector.denseBytes, bytes <= connectorBudget {
                retainedConnector = connector
            }
        }
        let t0 = Date()
        let r = try textEncoder!.encode(prompt, extraTokens: extraTokens)
        eval(r.0, r.1)
        if ProcessInfo.processInfo.environment["LTX_TIMING"] != nil { print(String(format: "  Text: %.1f s", Date().timeIntervalSince(t0))) }
        if extraTokens == nil {
            if promptCache.count == 4 { promptCache.removeFirst() }
            promptCache.append((prompt, r))
        }
        return r
    }

    func transformer() throws -> LTX2Transformer {
        if let t = transformerStore { return t }
        guard let f = file("transformer") else { throw SDXLError.unsupported("LTX package is missing the transformer.") }
        let t0 = Date()
        let t = try LTX2Transformer(url: f)
        t.setPrecision(precision)
        if ProcessInfo.processInfo.environment["LTX_TIMING"] != nil { print(String(format: "  Transformer loaded in %.1f s", Date().timeIntervalSince(t0))) }
        loraCounts = loraData.isEmpty ? (0, 0) : t.setLoRAs(loraData)
        transformerStore = t
        return t
    }

    public func release() {
        releaseWeights()
        tokenizerCache = LTXTokenizerCache()
        promptCache.removeAll()
        Memory.clearCache()
    }

    /// centre crop to the aspect, resize, [-1, 1] float [H, W, 3]
    static func fitImage(_ img: MLXArray, width: Int, height: Int) -> MLXArray {
        let ih = img.dim(0), iw = img.dim(1)
        let scale = max(Double(height) / Double(ih), Double(width) / Double(iw))
        let ch = min(ih, Int((Double(height) / scale).rounded())), cw = min(iw, Int((Double(width) / scale).rounded()))
        let y = (ih - ch) / 2, x = (iw - cw) / 2
        let crop = SDXLImages(pixels: img[y ..< y + ch, x ..< x + cw].expandedDimensions(axis: 0)).resized(width: width, height: height)
        return crop.pixels[0].asType(.float32) / 127.5 - 1
    }

    static func videoPositions(frames f: Int, height h: Int, width w: Int, fps: Double) -> [[Float]] {
        var out: [[Float]] = []
        out.reserveCapacity(f * h * w)
        for i in 0 ..< f {
            let start = max(Double(i * 8 + 1 - 8), 0), end = max(Double((i + 1) * 8 + 1 - 8), 0)
            let t = Float((start + end) / 2 / fps)
            for y in 0 ..< h { for x in 0 ..< w { out.append([t, Float(y * 32) + 16, Float(x * 32) + 16]) } }
        }
        return out
    }

    static func audioPositions(_ n: Int) -> [[Float]] {
        (0 ..< n).map { i in
            let s = max(Double(i * 4 + 1 - 4), 0) * 160 / 16000, e = max(Double((i + 1) * 4 + 1 - 4), 0) * 160 / 16000
            return [Float((s + e) / 2)]
        }
    }

    /// LTX image preprocessing: H.264 round trip (reference: libx264 CRF 33) so the image looks like a video frame
    public static var crfQuality: Double? = 0.35
    static func crf(_ image: MLXArray) throws -> MLXArray {
        guard let q = crfQuality else { return image }
        return try VideoWriter.h264RoundTrip(image, quality: q)
    }

    /// Best-FaceID reference pixels like ComfyUI common_upscale(bilinear, center): crop to the aspect (Python rounding),
    /// bilinear without antialiasing (half-pixel centres), [-1, 1] float [H, W, 3]. No H.264 round trip.
    public static func portraitPixels(_ img: MLXArray, width: Int, height: Int) -> MLXArray {
        let ih = img.dim(0), iw = img.dim(1)
        let oldAspect = Double(iw) / Double(ih), newAspect = Double(width) / Double(height)
        var x = 0, y = 0
        if oldAspect > newAspect { x = Int(((Double(iw) - Double(iw) * (newAspect / oldAspect)) / 2).rounded(.toNearestOrEven)) }
        else if oldAspect < newAspect { y = Int(((Double(ih) - Double(ih) * (oldAspect / newAspect)) / 2).rounded(.toNearestOrEven)) }
        let src = img[y ..< ih - y, x ..< iw - x, ..<3].asType(.float32) / 255
        func axis(_ n: Int, _ out: Int) -> (MLXArray, MLXArray, MLXArray) {
            let scale = Double(n) / Double(out)
            var i0 = [Int32](), i1 = [Int32](), l = [Float]()
            for o in 0 ..< out {
                let s = max((Double(o) + 0.5) * scale - 0.5, 0)
                let a = min(Int(s), n - 1)
                i0.append(Int32(a)); i1.append(Int32(min(a + 1, n - 1))); l.append(Float(s - Double(a)))
            }
            return (MLXArray(i0), MLXArray(i1), MLXArray(l))
        }
        let (y0, y1, ly) = axis(src.dim(0), height), (x0, x1, lx) = axis(src.dim(1), width)
        let ly3 = ly.reshaped(-1, 1, 1), lx3 = lx.reshaped(1, -1, 1)
        let rows = src.take(y0, axis: 0) * (1 - ly3) + src.take(y1, axis: 0) * ly3
        let out = rows.take(x0, axis: 1) * (1 - lx3) + rows.take(x1, axis: 1) * lx3
        return out * 2 - 1
    }

    /// FaceID reference tokens for one stage canvas (h, w in latent cells): each still encoded on its own, then joined
    /// in time (a second view of the same person = second latent frame); positions like a clip starting at frame 0.
    func faceTokens(_ face: LTX2FaceID, height h: Int, width w: Int, fps: Double) throws -> (tokens: MLXArray, positions: [[Float]]) {
        guard let ve = file("vae_encoder") else { throw SDXLError.unsupported("LTX package is missing the video encoder.") }
        let enc = try LTX2VideoEncoder(url: ve)
        let zs = face.references.map { img -> MLXArray in
            let z = enc.encode(Self.portraitPixels(img, width: w * 32, height: h * 32).reshaped(1, 1, h * 32, w * 32, 3))  // [1, 128, 1, h, w]
            eval(z); return z
        }
        let z = concatenated(zs, axis: 2)
        let tokens = z.transposed(0, 2, 3, 4, 1).reshaped(1, zs.count * h * w, 128).asType(.float32)
        eval(tokens)
        Memory.clearCache()
        return (tokens, Self.videoPositions(frames: zs.count, height: h, width: w, fps: fps))
    }

    /// Text to video+audio. width/height multiples of 32, frames 8k+1.
    /// Image condition for a stage: encoded first frame tokens -> (latent with the tokens, clean, mask)
    func condition(_ vx: MLXArray, image: MLXArray?, strength: Float, f: Int, h: Int, w: Int) throws -> (MLXArray, MLXArray?, [Float]?) {
        guard let image else { return (vx, nil, nil) }
        guard let ve = file("vae_encoder") else { throw SDXLError.unsupported("LTX package is missing the video encoder.") }
        let px = Self.fitImage(try Self.crf(image), width: w * 32, height: h * 32)
        let z = try LTX2VideoEncoder(url: ve).encode(px.reshaped(1, 1, h * 32, w * 32, 3))  // [1, 128, 1, h, w]
        let tok = z.transposed(0, 2, 3, 4, 1).reshaped(1, h * w, 128).asType(.float32)
        let rest = vx[0..., (h * w)...]
        Memory.clearCache()
        return (concatenated([tok, rest], axis: 1), concatenated([tok, MLXArray.zeros(rest.shape)], axis: 1),
                Array(repeating: 1 - strength, count: h * w) + Array(repeating: 1, count: (f - 1) * h * w))
    }

    /// Denoised video only, [time, height, width, 128]. Excludes appended FaceID/keyframe tokens.
    public typealias Preview = (MLXArray, Int, Int) -> Void

    /// One completed phase of this run, with elapsed wall time in seconds.
    public typealias Timing = (_ phase: String, _ seconds: TimeInterval) -> Void

    private struct PhaseTimer {
        let start = ProcessInfo.processInfo.systemUptime
        func finish(_ name: String, _ report: Timing?, detail: String? = nil) {
            let elapsed = ProcessInfo.processInfo.systemUptime - start
            if ProcessInfo.processInfo.environment["LTX_TIMING"] != nil {
                print(String(format: "  %@: %.1f s", name, elapsed))
            }
            report?(name + (detail.map { " · " + $0 } ?? ""), elapsed)
        }
    }

    /// x0-Euler over `sigmas` on joint video/audio tokens.
    func denoise(_ vx0: MLXArray, _ ax0: MLXArray, clean: MLXArray?, mask: [Float]?, grid: (Int, Int, Int), audioTokens: Int,
                 text: (MLXArray, MLXArray), fps: Double, sigmas: [Float], guidance: LTX2Guidance? = nil, negText: (MLXArray, MLXArray)? = nil,
                 extraPositions: [[Float]] = [], faceTokens: Int = 0, ancestralSeed: UInt64? = nil, preview: Preview?, progress: (Int, Int) -> Bool, stepOffset: Int, totalSteps: Int,
                 timing: Timing?) throws -> (MLXArray, MLXArray) {
        var vx = vx0, ax = ax0
        let cold = transformerStore == nil
        let load = PhaseTimer()
        let t = try transformer()
        if cold { load.finish("Transformer load", timing) }
        let stage = PhaseTimer()
        var inputs = LTX2Transformer.Inputs(video: vx, audio: ax, videoPositions: Self.videoPositions(frames: grid.0, height: grid.1, width: grid.2, fps: fps) + extraPositions,
                                            audioPositions: Self.audioPositions(audioTokens), videoText: text.0, audioText: text.1)
        inputs.videoMask = mask
        let maskArr = mask.map { MLXArray($0).reshaped(1, -1, 1) }
        var rope = t.rope(inputs)
        if faceTokens > 0 { rope = t.rotatingReference(rope, start: inputs.videoPositions.count - faceTokens, length: faceTokens) }
        if let ancestralSeed { MLXRandom.seed(ancestralSeed) }
        for i in 0 ..< sigmas.count - 1 {
            let s = sigmas[i], next = sigmas[i + 1]
            inputs.video = vx; inputs.audio = ax
            var (vv, av) = try t(inputs, sigma: s, rope: rope)
            if i == 0, stepOffset == 0, let d = ProcessInfo.processInfo.environment["LTX_DUMP_X0"] {
                try? save(arrays: ["x0": vx - s * vv, "x": vx, "ctx": text.0], url: URL(fileURLWithPath: d))
            }
            if let g = guidance {
                // guidance on x0 predictions: cond, uncond (negative text), perturbed (STG), isolated modalities
                var vc = vx - s * vv, ac = ax - s * av
                eval(vc, ac)
                var vu: MLXArray?, au: MLXArray?, vp: MLXArray?, ap: MLXArray?, vi: MLXArray?, ai: MLXArray?
                if let negText, g.videoCFG != 1 || g.audioCFG != 1 {
                    var ni = inputs; ni.videoText = negText.0; ni.audioText = negText.1
                    let (v, a) = try t(ni, sigma: s, rope: rope)
                    vu = vx - s * v; au = ax - s * a; eval(vu!, au!)
                }
                if g.stg != 0 {
                    let (v, a) = try t(inputs, sigma: s, rope: rope, perturbation: .init(skipVideoSelf: g.stgBlocks, skipAudioSelf: g.stgBlocks))
                    vp = vx - s * v; ap = ax - s * a; eval(vp!, ap!)
                }
                if g.modality != 1 {
                    let (v, a) = try t(inputs, sigma: s, rope: rope, perturbation: .init(isolateModalities: true))
                    vi = vx - s * v; ai = ax - s * a; eval(vi!, ai!)
                }
                vc = LTX2Guidance.combine(vc, vu, vp, vi, cfg: g.videoCFG, stg: g.stg, modality: g.modality, rescale: g.rescale)
                ac = LTX2Guidance.combine(ac, au, ap, ai, cfg: g.audioCFG, stg: g.stg, modality: g.modality, rescale: g.rescale)
                // back to velocities so the update below stays the same
                vv = (vx - vc) / s; av = (ax - ac) / s
            }
            // Keep the original Euler update (including its rounding) independent of the preview.
            func finishStep(_ estimate: @autoclosure () -> MLXArray) throws {
                let step = stepOffset + i + 1
                if !progress(step, totalSteps) { throw SDXLError.interrupted }
                if let preview {
                    let (f, h, w) = grid
                    preview(estimate()[0, ..<(f * h * w)].reshaped(f, h, w, 128), step, totalSteps)
                }
            }
            if ancestralSeed != nil {
                // Euler ancestral (eta 1, rectified flow): down to σ_down = σ_next²/σ, renoise to σ_next (LTX-2.5 distilled)
                var vx0 = vx - s * vv
                if let maskArr, let clean { vx0 = vx0 * maskArr + clean * (1 - maskArr) }
                let ax0 = ax - s * av
                if next == 0 {
                    vx = vx0; ax = ax0
                } else {
                    let nv = MLXRandom.normal(vx.shape), na = MLXRandom.normal(ax.shape)
                    let down = next * next / s
                    let r = down / s
                    let an = 1 - next, ad = 1 - down
                    let c = max(next * next - down * down * an * an / (ad * ad), 0).squareRoot()
                    vx = (an / ad) * (r * vx + (1 - r) * vx0) + c * nv
                    ax = (an / ad) * (r * ax + (1 - r) * ax0) + c * na
                    if let maskArr, let clean { vx = vx * maskArr + clean * (1 - maskArr) }
                }
                eval(vx, ax)
                try finishStep(vx0)
                continue
            }
            var maskedEstimate: MLXArray?
            if let maskArr, let clean {
                // x0 = x − σ·v, pinned to the clean condition outside the mask; Euler step on x0
                let x0 = (vx - s * vv) * maskArr + clean * (1 - maskArr)
                maskedEstimate = x0
                vx = vx + (next - s) * (vx - x0) / s
            } else {
                vx = vx + (next - s) * vv
            }
            ax = ax + (next - s) * av
            eval(vx, ax)
            try finishStep(maskedEstimate ?? (inputs.video - s * vv))
        }
        stage.finish(stepOffset == 0 ? "Stage 1" : "Stage 2", timing,
                     detail: "\(grid.2 * 32)×\(grid.1 * 32) · \(sigmas.count - 1) steps")
        return (vx, ax)
    }

    private struct SpatialPass {
        let scale: LTX2Upsampler.Scale
        let upscaler: URL
        let encoder: URL
        let h, w: Int
    }

    /// Resolve before loading the transformer. Full and single-stage runs
    /// don't need an upsampler, even if a workflow remembers a scale.
    private func spatialPass(_ scale: LTX2Upsampler.Scale, width: Int, height: Int) throws -> SpatialPass {
        guard scale == .x2 || !is25 else { throw SDXLError.unsupported("The 1.5× upsampler requires LTX-2.3.") }
        guard let encoder = file("vae_encoder") else { throw SDXLError.unsupported("Missing LTX video encoder.") }
        let own = isCheckpoint ? nil : packagedUpscaler(package, scale: scale)
        guard let url = own ?? donorUpscaler(scale), LTX2Upsampler.scale(of: url) == scale else {
            let name = scale == .x2 ? "ltx-2.3-spatial-upscaler-x2-1.1" : "ltx-2.3-spatial-upscaler-x1.5-1.0"
            throw SDXLError.unsupported("Missing LTX \(scale.rawValue) upsampler. Put \(name).safetensors from Lightricks/LTX-2.3 in models/latent_upscale_models.")
        }
        return SpatialPass(scale: scale, upscaler: url, encoder: encoder,
                           h: scale.inputSize(height / 32), w: scale.inputSize(width / 32))
    }

    private func upsample(_ latent: MLXArray, pass: SpatialPass, width: Int, height: Int, timing: Timing?) throws -> MLXArray {
        let timer = PhaseTimer()
        let enc = try LTX2VideoEncoder(url: pass.encoder)
        let mean = enc.mean.asType(.float32).reshaped(1, -1, 1, 1, 1), sd = enc.std.asType(.float32).reshaped(1, -1, 1, 1, 1)
        var upl = try LTX2Upsampler(url: pass.upscaler, scale: pass.scale)(latent * sd + mean).asType(.float32)
        // For a non-integral grid the stride-2 filter samples from the top left.
        // Trim only the surplus end sample, before conditioning at the target size.
        if pass.scale == .x1_5 {
            upl = upl[0..., 0..., 0..., ..<(height / 32), ..<(width / 32)]
        }
        upl = (upl - mean) / sd
        eval(upl)
        timer.finish("Upsampler", timing, detail: pass.upscaler.lastPathComponent)
        return upl
    }

    /// Text/image to video+audio. `twoStage`: reduced resolution, latent upsampler, 3 refinement steps (like the Suite's
    /// distilled pipeline); otherwise one stage at full resolution. `fullResolution`: both stages at full size, without the
    /// upsampler (Suite "Full"). width/height multiples of 32 (64 for 2×), frames 8k+1.
    public func generate(prompt: String, width: Int, height: Int, frames: Int, fps: Double, seed: UInt64, twoStage: Bool = false, fullResolution: Bool = false,
                         spatialScale: LTX2Upsampler.Scale = .x2, sigmas: [Float] = distilledSigmas, refineSigmas: [Float]? = nil,
                         image: MLXArray? = nil, imageStrength: Float = 1, guidance: LTX2Guidance? = nil, faceID: LTX2FaceID? = nil,
                         preview: Preview? = nil, timing: Timing? = nil, progress: (Int, Int) -> Bool) throws -> LTX2Video {
        let spatial = twoStage && !fullResolution ? try spatialPass(spatialScale, width: width, height: height) : nil
        let refineSigmas = refineSigmas ?? defaultRefineSigmas
        let textTimer = PhaseTimer()
        // Redgraft reference profile (Suite ltx25_redgraft): plain Euler, refinement from 0.85, stage-2 noise from the seed
        let redgraft = profile == "ltx25_redgraft_reference_v1"
        var negText: (MLXArray, MLXArray)?
        if let guidance, guidance.videoCFG != 1 || guidance.audioCFG != 1 {
            let keep = keepTextEncoder
            keepTextEncoder = true
            defer { keepTextEncoder = keep }
            negText = try encode(guidance.negative)
        }
        let text = try faceID?.arcface.map { try encode(prompt, extraTokens: $0) } ?? encode(prompt)
        textTimer.finish("Text total", timing)
        let f = (frames + 7) / 8
        var h = spatial?.h ?? height / 32, w = spatial?.w ?? width / 32
        // FaceID: clean reference tokens (timestep 0) after the video tokens, at each stage's resolution
        var face: (tokens: MLXArray, positions: [[Float]])?
        func withFace(_ v: MLXArray, _ clean: MLXArray?, _ mask: [Float]?, h: Int, w: Int) throws -> (MLXArray, MLXArray?, [Float]?) {
            guard let faceID else { face = nil; return (v, clean, mask) }
            let r = try faceTokens(faceID, height: h, width: w, fps: fps)
            face = r
            let n = v.dim(1), nr = r.tokens.dim(1)
            return (concatenated([v, r.tokens], axis: 1), concatenated([clean ?? MLXArray.zeros(v.shape), r.tokens], axis: 1),
                    (mask ?? Array(repeating: 1, count: n)) + Array(repeating: 0, count: nr))
        }
        let audioTokens = Int((Double(frames) / fps * 25).rounded())
        let total = sigmas.count - 1 + (twoStage ? refineSigmas.count - 1 : 0)
        MLXRandom.seed(seed)
        var vx = MLXRandom.normal([1, f * h * w, 128]).asType(.bfloat16).asType(.float32)
        MLXRandom.seed(seed + 1)
        var ax = MLXRandom.normal([1, audioTokens, 128]).asType(.bfloat16).asType(.float32)
        var (v1, clean, mask) = try condition(vx, image: image, strength: imageStrength, f: f, h: h, w: w)
        (v1, clean, mask) = try withFace(v1, clean, mask, h: h, w: w)
        (vx, ax) = try denoise(v1, ax, clean: clean, mask: mask, grid: (f, h, w), audioTokens: audioTokens, text: text, fps: fps,
                               sigmas: sigmas, guidance: guidance, negText: negText, extraPositions: face?.positions ?? [],
                               faceTokens: face?.tokens.dim(1) ?? 0, ancestralSeed: is25 && !redgraft && guidance == nil ? seed + 10000 : nil,
                               preview: preview, progress: progress, stepOffset: 0, totalSteps: total, timing: timing)
        vx = vx[0..., ..<(f * h * w)]
        if let d = ProcessInfo.processInfo.environment["LTX_DUMP1"] { try? save(arrays: ["video": vx, "audio": ax], url: URL(fileURLWithPath: d)) }
        if twoStage {
            // A zero-strength refinement still needs the spatial upsample.
            Memory.clearCache()
            if let spatial {
                let low = vx.reshaped(1, f, h, w, 128).transposed(0, 4, 1, 2, 3)
                let upl = try upsample(low, pass: spatial, width: width, height: height, timing: timing)
                Memory.clearCache()
                h = upl.dim(3); w = upl.dim(4)
                vx = upl.transposed(0, 2, 3, 4, 1).reshaped(1, f * h * w, 128)
            }
        }
        if twoStage && refineSigmas.count > 1 {
            let s0 = refineSigmas[0]
            MLXRandom.seed(redgraft ? seed : seed + 2)
            let nv = MLXRandom.normal(vx.shape).asType(.bfloat16).asType(.float32)
            MLXRandom.seed(redgraft ? seed : seed + 2)
            let na = MLXRandom.normal(ax.shape).asType(.bfloat16).asType(.float32)
            var v2 = nv * s0 + vx * (1 - s0)
            let a2 = na * s0 + ax * (1 - s0)
            (v2, clean, mask) = try condition(v2, image: image, strength: imageStrength, f: f, h: h, w: w)
            (v2, clean, mask) = try withFace(v2, clean, mask, h: h, w: w)
            if let refineLoRAData, let t = transformerStore {
                loraCounts = t.setLoRAs(refineLoRAData)
            }
            defer {
                // A retained transformer must start its next run at stage one, even after cancellation.
                if refineLoRAData != nil, let t = transformerStore {
                    loraCounts = t.setLoRAs(loraData)
                }
            }
            (vx, ax) = try denoise(v2, a2, clean: clean, mask: mask, grid: (f, h, w), audioTokens: audioTokens, text: text, fps: fps,
                                   sigmas: refineSigmas, extraPositions: face?.positions ?? [], faceTokens: face?.tokens.dim(1) ?? 0,
                                   ancestralSeed: is25 && !redgraft ? seed + 20000 : nil, preview: preview, progress: progress, stepOffset: sigmas.count - 1, totalSteps: total, timing: timing)
            vx = vx[0..., ..<(f * h * w)]
        }
        if !keepTransformer { transformerStore = nil }
        Memory.clearCache()
        let latent = vx.reshaped(1, f, h, w, 128).transposed(0, 4, 1, 2, 3)
        if let d = ProcessInfo.processInfo.environment["LTX_DUMP"] {
            try? save(arrays: ["video": latent, "audio": ax.reshaped(1, audioTokens, 8, 16).transposed(0, 2, 1, 3)], url: URL(fileURLWithPath: d))
        }
        return try decode(latent: latent, audio: ax.reshaped(1, audioTokens, 8, 16).transposed(0, 2, 1, 3), fps: fps, timing: timing)
    }

    /// One keyframe: image (uint8 [H, W, 3]) at a pixel frame index
    public struct Keyframe {
        public var image: MLXArray, index: Int, strength: Float
        public init(image: MLXArray, index: Int, strength: Float) { self.image = image; self.index = index; self.strength = strength }
    }

    /// Keyframe interpolation (ltx_pipelines_mlx keyframe_interpolation): keyframe tokens are appended with their own
    /// positions; stage 1 at reduced resolution with the dev model and guidance, spatial upsampler, stage 2 with the distill
    /// LoRA (`refineLoRAs`) on the stage-2 sigmas without guidance. width/height multiples of 64.
    public func generateKeyframes(prompt: String, keyframes: [Keyframe], width: Int, height: Int, frames: Int, fps: Double, seed: UInt64,
                                  spatialScale: LTX2Upsampler.Scale = .x2, stage1Steps: Int = 20, refineSigmas: [Float] = stage2Sigmas, guidance: LTX2Guidance = LTX2Guidance(),
                                  refineLoRAs: [LoRASpec], preview: Preview? = nil, timing: Timing? = nil, progress: (Int, Int) -> Bool) throws -> LTX2Video {
        let textTimer = PhaseTimer()
        let spatial = try spatialPass(spatialScale, width: width, height: height)
        let baseLoRAs = loraSpecs
        defer { try? setLoRAs(baseLoRAs) }
        var negText: (MLXArray, MLXArray)?
        if guidance.videoCFG != 1 || guidance.audioCFG != 1 {
            let keep = keepTextEncoder
            keepTextEncoder = true
            defer { keepTextEncoder = keep }
            negText = try encode(guidance.negative)
        }
        let text = try encode(prompt)
        textTimer.finish("Text total", timing)
        let f = (frames + 7) / 8
        var h = spatial.h, w = spatial.w
        let audioTokens = Int((Double(frames) / fps * 25).rounded())
        // keyframe tokens at both stage resolutions (images H.264 round-tripped once)
        let ve = spatial.encoder
        let prepared = try keyframes.map { try Self.crf($0.image) }
        func tokens(_ hh: Int, _ ww: Int) throws -> [MLXArray] {
            let enc = try LTX2VideoEncoder(url: ve)
            let r = prepared.map { img -> MLXArray in
                let px = Self.fitImage(img, width: ww * 32, height: hh * 32)
                let z = enc.encode(px.reshaped(1, 1, hh * 32, ww * 32, 3))
                let t = z.transposed(0, 2, 3, 4, 1).reshaped(1, hh * ww, 128).asType(.float32)
                eval(t); return t
            }
            Memory.clearCache()
            return r
        }
        func positions(_ hh: Int, _ ww: Int) -> [[Float]] {
            keyframes.flatMap { k -> [[Float]] in
                let t = Float((0.5 + Double(k.index)) / fps)
                return (0 ..< hh * ww).map { i in [t, Float(i / ww * 32) + 16, Float(i % ww * 32) + 16] }
            }
        }
        func appendKeyframes(_ gen: MLXArray, _ toks: [MLXArray], sigma: Float, seed: UInt64) -> (MLXArray, MLXArray, [Float]) {
            let n = gen.dim(1)
            let all = concatenated([gen] + toks, axis: 1)
            let clean = concatenated([gen] + toks, axis: 1)
            var mask = [Float](repeating: 1, count: n)
            for (k, t) in zip(keyframes, toks) { mask += [Float](repeating: 1 - k.strength, count: t.dim(1)) }
            MLXRandom.seed(seed)
            let noise = MLXRandom.normal(all.shape).asType(.bfloat16).asType(.float32)
            let m = MLXArray(mask).reshaped(1, -1, 1) * sigma
            return (noise * m + clean * (1 - m), clean, mask)
        }
        let total = stage1Steps + refineSigmas.count - 1

        // stage 1: half resolution, dev model + guidance
        let half = try tokens(h, w)
        try setLoRAs(baseLoRAs)
        let sig1 = LTX2Guidance.schedule(steps: stage1Steps, tokens: f * h * w)
        var (vx, clean, mask) = appendKeyframes(MLXArray.zeros([1, f * h * w, 128]), half, sigma: 1, seed: seed)
        MLXRandom.seed(seed + 1)
        var ax = MLXRandom.normal([1, audioTokens, 128]).asType(.bfloat16).asType(.float32)
        (vx, ax) = try denoise(vx, ax, clean: clean, mask: mask, grid: (f, h, w), audioTokens: audioTokens, text: text, fps: fps,
                               sigmas: sig1, guidance: guidance, negText: negText, extraPositions: positions(h, w),
                               preview: preview, progress: progress, stepOffset: 0, totalSteps: total, timing: timing)
        let gen1 = vx[0..., ..<(f * h * w)]

        // upsample in the encoder's latent statistics
        Memory.clearCache()
        let latent1 = gen1.reshaped(1, f, h, w, 128).transposed(0, 4, 1, 2, 3)
        let upl = try upsample(latent1, pass: spatial, width: width, height: height, timing: timing)
        Memory.clearCache()
        h = upl.dim(3); w = upl.dim(4)
        let upTokens = upl.transposed(0, 2, 3, 4, 1).reshaped(1, f * h * w, 128)

        if refineSigmas.count == 1 {
            if !keepTransformer { transformerStore = nil }
            Memory.clearCache()
            return try decode(latent: upl, audio: ax.reshaped(1, audioTokens, 8, 16).transposed(0, 2, 1, 3), fps: fps, timing: timing)
        }

        // stage 2: full resolution, distill LoRA, no guidance
        let full = try tokens(h, w)
        try setLoRAs(baseLoRAs + refineLoRAs)
        let s0 = refineSigmas[0]
        var (v2, clean2, mask2) = appendKeyframes(upTokens, full, sigma: s0, seed: seed + 2)
        MLXRandom.seed(seed + 2)
        let na = MLXRandom.normal(ax.shape).asType(.bfloat16).asType(.float32)
        var a2 = na * s0 + ax * (1 - s0)
        (v2, a2) = try denoise(v2, a2, clean: clean2, mask: mask2, grid: (f, h, w), audioTokens: audioTokens, text: text, fps: fps,
                               sigmas: refineSigmas, extraPositions: positions(h, w),
                               preview: preview, progress: progress, stepOffset: stage1Steps, totalSteps: total, timing: timing)
        if !keepTransformer { transformerStore = nil }
        Memory.clearCache()
        let latent = v2[0..., ..<(f * h * w)].reshaped(1, f, h, w, 128).transposed(0, 4, 1, 2, 3)
        return try decode(latent: latent, audio: a2.reshaped(1, audioTokens, 8, 16).transposed(0, 2, 1, 3), fps: fps, timing: timing)
    }

    /// video latent [1, 128, F, H, W] + audio latent [1, 8, T, 16] -> frames and 48 kHz audio
    public func decode(latent: MLXArray, audio audioLatent: MLXArray?, fps: Double, timing: Timing? = nil) throws -> LTX2Video {
        let timer = PhaseTimer()
        guard let vd = file("vae_decoder") else { throw SDXLError.unsupported("LTX package is missing the video decoder.") }
        let px = try LTX2VideoDecoder(url: vd).decode(latent)
        Memory.clearCache()
        var audio: MLXArray?
        if let audioLatent, let ad = file("audio_vae"), let voc = file("vocoder") {
            let mel = try LTX2AudioDecoder(url: ad).decode(audioLatent)
            audio = try LTX2Vocoder(url: voc)(mel)
            Memory.clearCache()
        }
        eval(px)
        if let audio { eval(audio) }
        timer.finish("Decoder", timing, detail: audio == nil ? "video" : "video + audio")
        return LTX2Video(frames: px, audio: audio, fps: fps)
    }
}
