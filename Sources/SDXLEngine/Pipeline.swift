// SDXL pipeline for ComfyUI-S: load an SDMLX package, encode text, sample, encode/decode images.
// All calls must come from one thread (the server's execution worker).

import Accelerate
import CoreGraphics
import Foundation
import ImageIO
import MLX
import MLXNN
import MLXRandom
import UniformTypeIdentifiers

/// Scoped to the current queue item. Standalone inference has no cancellation probe.
/// Only stop between units of work, never inside a Metal operation or compiled graph.
public enum RunCancellation {
    @TaskLocal public static var probe: (@Sendable () -> Bool)?
    public static var requested: Bool { probe?() == true }
    public static func check() throws {
        if requested { throw SDXLError.interrupted }
    }
}

public struct SDXLConditioning {
    /// Penultimate hidden states of CLIP-L and CLIP-G concatenated, shape [1, 77, 2048]
    public let context: MLXArray
    /// Pooled CLIP-G output, shape [1, 1280]
    public let pooled: MLXArray
    public let text: String
    /// ControlNets (Apply ControlNet). When sampling, the ones of the positive prompt count, for both prompts.
    public var controls: [SDXLControl] = []

    public init(context: MLXArray, pooled: MLXArray, text: String) {
        self.context = context
        self.pooled = pooled
        self.text = text
    }
}

public struct SDXLLatent {
    /// Shape [batch, height/8, width/8, 4] (MLX channel-last), already multiplied by the VAE scaling factor
    public var samples: MLXArray
    /// Inpainting: 1 where the image may change, shape [1, h/8, w/8, 1] (SDMLX/ComfyUI noise_mask)
    public var noiseMask: MLXArray?
    /// Inpainting: the padded work area; decoding crops back to (x, y, width, height) in pixels
    public var decodeCrop: (x: Int, y: Int, width: Int, height: Int)?
    /// Inpainting: original image and mask [1,H,W] to composite the decoded result into (SDMLX pixel composite)
    public var composite: (source: SDXLImages, mask: MLXArray)?
    public var width: Int { samples.dim(2) * 8 }
    public var height: Int { samples.dim(1) * 8 }
    public var batch: Int { samples.dim(0) }

    public init(samples: MLXArray) { self.samples = samples }

    public static func empty(width: Int, height: Int, batch: Int) -> SDXLLatent {
        SDXLLatent(samples: MLXArray.zeros([batch, height / 8, width / 8, 4]))
    }
}

/// Images as uint8 rasters, shape [batch, height, width, 3]
public struct SDXLImages {
    public let pixels: MLXArray
    /// Transparency, uint8 [B, H, W, 1]; nil = opaque. Kept for saving; image operations drop it.
    public let alpha: MLXArray?
    public var count: Int { pixels.dim(0) }
    public var width: Int { pixels.dim(2) }
    public var height: Int { pixels.dim(1) }
    public init(pixels: MLXArray, alpha: MLXArray? = nil) { self.pixels = pixels; self.alpha = alpha }

    static func joined(_ images: [SDXLImages]) -> SDXLImages {
        if images.count == 1 { return images[0] }
        let transparent = images.contains { $0.alpha != nil }
        return SDXLImages(pixels: concatenated(images.map(\.pixels), axis: 0), alpha: transparent ? concatenated(images.map {
            $0.alpha ?? MLXArray.full([$0.count, $0.height, $0.width, 1], values: MLXArray(UInt8(255)))
        }, axis: 0) : nil)
    }

    /// Loads an image file (alpha is dropped, like ComfyUI's LoadImage IMAGE output).
    public static func load(url: URL) throws -> (images: SDXLImages, mask: MLXArray) {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(src, 0, [kCGImageSourceShouldCache: true] as CFDictionary)
        else { throw SDXLError.missingFile(url.path) }
        // Apply EXIF orientation like PIL's exif_transpose
        var image = cg
        if let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
           let o = props[kCGImagePropertyOrientation] as? UInt32, o != 1,
           let thumb = CGImageSourceCreateThumbnailAtIndex(src, 0, [
               kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceCreateThumbnailFromImageAlways: true,
               kCGImageSourceThumbnailMaxPixelSize: max(cg.width, cg.height),
           ] as CFDictionary) {
            image = thumb
        }
        let w = image.width, h = image.height
        // Non-premultiplied RGBA like PIL: colours under transparent (masked) pixels must survive for inpainting
        var format = vImage_CGImageFormat(bitsPerComponent: 8, bitsPerPixel: 32,
                                          colorSpace: Unmanaged.passUnretained(CGColorSpace(name: CGColorSpace.sRGB)!),
                                          bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                                          version: 0, decode: nil, renderingIntent: .defaultIntent)
        var buffer = vImage_Buffer()
        guard vImageBuffer_InitWithCGImage(&buffer, &format, nil, image, vImage_Flags(kvImageNoFlags)) == kvImageNoError else {
            throw SDXLError.unsupported("Could not read image: \(url.lastPathComponent)")
        }
        defer { free(buffer.data) }
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        for row in 0 ..< h {
            memcpy(&bytes[row * w * 4], buffer.data.advanced(by: row * buffer.rowBytes), w * 4)
        }
        let rgba = MLXArray(bytes, [1, h, w, 4])
        let alpha = rgba[0..., 0..., 0..., 3].asType(.float32) / 255
        // ComfyUI mask = 1 - alpha (1 where transparent)
        let hasAlpha = image.alphaInfo != .none && image.alphaInfo != .noneSkipLast && image.alphaInfo != .noneSkipFirst
        let mask = hasAlpha ? (1 - alpha) : MLXArray.zeros([1, 64, 64])
        return (SDXLImages(pixels: rgba[0..., 0..., 0..., ..<3]), mask)
    }
}

public enum SDXLError: LocalizedError {
    case missingFile(String)
    case interrupted
    case unsupported(String)

    public var errorDescription: String? {
        switch self {
        case .missingFile(let f): return "File not found: \(f)"
        case .interrupted: return "Processing interrupted"
        case .unsupported(let m): return m
        }
    }
}

public struct SampleOptions {
    public var sampler = "euler"
    public var scheduler = "simple"
    public var steps = 20
    public var cfg: Float = 7
    public var denoise: Double = 1
    public var upscaleMask: UpscaleDenoise?
    public var seed: UInt64 = 0
    /// KSamplerAdvanced: an explicit sigma curve (start/end steps) and whether noise is added to the latent.
    public var sigmasOverride: [Double]?
    public var addNoise = true
    /// Differential Diffusion strength (nil = off): the inpaint mask becomes a per-step threshold of itself.
    public var differential: Double?
    /// IP-Adapters on the model, in the order they were applied
    public var ipAdapters: [IPAdapterPatch] = []
    public init() {}
}

/// Memory other processes do not need right now (free + inactive, like psutil's "available" that ComfyUI uses).
public func systemAvailableMemory() -> Int {
    var info = vm_statistics64_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count) }
    }
    return kr == KERN_SUCCESS ? (Int(info.free_count) + Int(info.inactive_count)) * Int(getpagesize()) : 0
}

/// How much memory the engine may use. Chosen from the app's memory setting and what is free.
public struct MemoryPolicy: Equatable {
    public var name: String
    /// MLX buffer cache kept for reuse (bytes). Larger is a bit faster, smaller keeps the footprint low.
    public var cacheLimit: Int
    /// Decode in tiles when the image has more pixels than this.
    public var tiledDecodeAbovePixels: Int
    /// Run the conditional and unconditional model passes one after the other instead of as a batch of two.
    public var sequentialCFG: Bool
    /// Free the text encoders while sampling; they are reloaded from disk for the next prompt.
    public var unloadTextEncoders: Bool
    /// Keep a copy of LoRA-patched weights in memory (fast switching) instead of rereading them from disk.
    public var keepLoRABaseInMemory: Bool
    /// Flow models (MOSS, Z-Image, Qwen 2.1, FLUX.2, Krea 2): free the text encoder (8–16 GB) before sampling, like SDMLX.
    /// Encoded prompts stay cached, so it is only reloaded (1–3 s) when the prompt text changes. The transformer stays.
    public var releaseTextEncoderForSampling = true

    /// Before each run the text encoder is kept (and the larger cache used) only when the Mac has enough memory free.
    public var keepsTextEncoderIfItFits = false
    var conserveMemory = false

    /// Speed first, as far as the Mac allows.
    public static func performance(ram: Int) -> MemoryPolicy {
        var p = MemoryPolicy(name: "performance", cacheLimit: 4_000_000_000, tiledDecodeAbovePixels: 1_500_000,
                             sequentialCFG: false, unloadTextEncoders: false, keepLoRABaseInMemory: true)
        p.keepsTextEncoderIfItFits = true
        return p
    }
    /// Economical on Macs with more than 48 GB: without steps that cost time in every run.
    public static let economical = MemoryPolicy(name: "economical", cacheLimit: 2_000_000_000, tiledDecodeAbovePixels: 1_500_000,
                                              sequentialCFG: false, unloadTextEncoders: false, keepLoRABaseInMemory: false)
    public static let balanced = MemoryPolicy(name: "balanced", cacheLimit: 2_000_000_000, tiledDecodeAbovePixels: 600_000,
                                              sequentialCFG: false, unloadTextEncoders: false, keepLoRABaseInMemory: false)
    public static let lowMemory = MemoryPolicy(name: "low_memory", cacheLimit: 512_000_000, tiledDecodeAbovePixels: 300_000,
                                               sequentialCFG: true, unloadTextEncoders: true, keepLoRABaseInMemory: false)

    /// The app's memory setting. Automatic: use what is free, be economical when it is not. Economical: always.
    /// `available`: memory this process could use right now.
    public static func current(economical: Bool, available: Int, ram: Int = Int(ProcessInfo.processInfo.physicalMemory)) -> MemoryPolicy {
        if !economical, ram > 24_000_000_000, available >= 24_000_000_000 { return .performance(ram: ram) }
        var policy = forAssist("auto", ram: ram)
        policy.conserveMemory = economical
        return policy
    }

    /// Fixed levels for tests (COMFY_SWIFT_MEMORY_ASSIST).
    public static func forAssist(_ mode: String, ram: Int = Int(ProcessInfo.processInfo.physicalMemory)) -> MemoryPolicy {
        switch mode {
        case "low_memory": return .lowMemory
        case "balanced": return .balanced
        case "max_performance", "off": return .performance(ram: ram)
        default:
            if ram <= 24_000_000_000 { return .lowMemory }
            if ram <= 48_000_000_000 { return .balanced }
            return .economical
        }
    }
}

public final class SDXLModel {
    public let packageURL: URL
    let unet: UNetModel
    private var _clipL: CLIPTextModel?
    private var _clipG: CLIPTextModel?
    let configDir: URL
    let vae: Autoencoder
    let tokenizer: CLIPTokenizer
    let dType: DType = .float16
    let vaeDType: DType = .float32  // bfloat16 saves ~25% decode memory but shows visible deviations (PSNR ~37 dB)
    let sigmas: DiscreteSigmas
    private var compiledSteps: [StepLayout: ([MLXArray]) -> [MLXArray]] = [:]
    /// LoRAs with a schedule that are on the UNet's layers right now (UNetAdapters.swift)
    var scheduledLoRAs: [LoRASpec] = []
    var textCache: [String: SDXLConditioning] = [:]

    // LoRA state (see LoRA.swift)
    var unetTargets: [String: [LoRATarget]]
    var clipLTargets: [String: [LoRATarget]]
    var clipGTargets: [String: [LoRATarget]]
    var baseWeights: [String: MLXArray] = [:]
    /// Parameters that currently hold LoRA-merged values ("component|key").
    var patchedKeys: Set<String> = []
    var appliedUNetLoRAs: [LoRASpec] = []
    var appliedClipLoRAs: [LoRASpec] = []
    public internal(set) var lastLoRAReport: (matched: Int, unmatched: Int) = (0, 0)

    /// Memory behaviour; set before each run.
    public var policy = MemoryPolicy.forAssist("auto") {
        didSet { Memory.cacheLimit = policy.cacheLimit }
    }
    /// Original diffusers key and part index for each of our parameter keys ("unet|key"), to reread weights from disk.
    var weightSource: [String: (component: SDXLComponent, key: String, part: Int)] = [:]

    var clipL: CLIPTextModel {
        get throws {
            if _clipL == nil { try reloadTextEncoders() }
            return _clipL!
        }
    }
    var clipG: CLIPTextModel {
        get throws {
            if _clipG == nil { try reloadTextEncoders() }
            return _clipG!
        }
    }
    public var textEncodersLoaded: Bool { _clipL != nil }

    private func makeTextEncoders() throws -> (CLIPTextModel, [String], CLIPTextModel, [String]) {
        let l = CLIPTextModel(configuration: try loadJSON(configDir.appending(path: "clip_l.json"), CLIPTextModelConfiguration.self))
        let lk = try Self.load(try componentArrays(.clipL), l, clipRemap, dType)
        let g = CLIPTextModel(configuration: try loadJSON(configDir.appending(path: "clip_g.json"), CLIPTextModelConfiguration.self))
        let gk = try Self.load(try componentArrays(.clipG), g, clipRemap, dType)
        eval(l, g)
        return (l, lk, g, gk)
    }

    private func reloadTextEncoders() throws {
        let (l, _, g, _) = try makeTextEncoders()
        _clipL = l
        _clipG = g
        appliedClipLoRAs = []  // fresh weights: LoRAs must be applied again
    }

    /// Frees the text encoders (low-memory mode). They come back on the next encode.
    public func unloadTextEncoders() {
        guard _clipL != nil else { return }
        _clipL = nil
        _clipG = nil
        for k in baseWeights.keys where k.hasPrefix("clipL|") || k.hasPrefix("clipG|") { baseWeights.removeValue(forKey: k) }
        patchedKeys = patchedKeys.filter { $0.hasPrefix("unet|") }
        appliedClipLoRAs = []
        Memory.clearCache()
    }

    /// True if the folder looks like an SDXL SDMLX package.
    public static func isSDXLPackage(_ url: URL) -> Bool {
        ["unet.safetensors", "clip_l.safetensors", "clip_g.safetensors", "vae.safetensors"].allSatisfy {
            FileManager.default.fileExists(atPath: url.appending(path: $0).path)
        }
    }

    /// The tensors of one component, with diffusers names (lazy: only what is used is read from disk).
    func componentArrays(_ c: SDXLComponent) throws -> [String: MLXArray] {
        if isCheckpoint { return try loadSDXLCheckpoint(packageURL, only: [c])[c] ?? [:] }
        let file = ["unet": "unet", "clipL": "clip_l", "clipG": "clip_g", "vae": "vae"][c.rawValue]!
        var arrays = try loadArrays(url: packageURL.appending(path: file + ".safetensors"))
        if c == .clipG, let fixed = Self.packageProjectionFix(packageURL, arrays["text_projection.weight"]) {
            arrays["text_projection.weight"] = fixed
        }
        return arrays
    }

    /// Some SDMLX packages store CLIP-G's text projection in open_clip orientation (x @ P) while the model
    /// applies it as a Linear layer (x @ Wᵀ), which changes the pooled prompt embedding compared with ComfyUI.
    /// If the package's source checkpoint is still on disk, compare and use the ComfyUI orientation.
    private static func packageProjectionFix(_ package: URL, _ w: MLXArray?) -> MLXArray? {
        guard let w, let d = try? Data(contentsOf: package.appending(path: "manifest.json")),
              let m = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
              let src = m["source_path"] as? String, FileManager.default.fileExists(atPath: src),
              let ckpt = try? loadArrays(url: URL(fileURLWithPath: src)),
              let p = ckpt["conditioner.embedders.1.model.text_projection"] else { return nil }
        let same = abs(w.asType(.float32) - p.asType(.float32)).max().item(Float.self) < 1e-3
        if same { print("CLIP-G projection in the SDMLX package is transposed. Using the ComfyUI orientation.") }
        return same ? p.transposed() : nil
    }

    private static func load(_ arrays: [String: MLXArray], _ model: Module, _ remap: (String, MLXArray) -> [(String, MLXArray)],
                             _ dType: DType) throws -> [String] {
        let weights = arrays.flatMap { remap($0.key, $0.value.asType(dType)) }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .none)
        return Array(arrays.keys)
    }

    /// True when loaded from a single-file checkpoint instead of an SDMLX package.
    public let isCheckpoint: Bool

    /// Loads an SDMLX package folder or an original single-file SDXL checkpoint (.safetensors).
    public init(packageURL: URL, configDir: URL) throws {
        self.packageURL = packageURL
        self.configDir = configDir
        isCheckpoint = packageURL.pathExtension.lowercased() == "safetensors"
        if isCheckpoint {
            guard isSDXLCheckpoint(packageURL) else { throw SDXLError.unsupported("Expected an SDXL checkpoint: \(packageURL.lastPathComponent)") }
        } else {
            for f in ["unet.safetensors", "clip_l.safetensors", "clip_g.safetensors", "vae.safetensors"] {
                if !FileManager.default.fileExists(atPath: packageURL.appending(path: f).path) {
                    throw SDXLError.missingFile(packageURL.appending(path: f).path)
                }
            }
        }
        unet = UNetModel(configuration: try loadJSON(configDir.appending(path: "unet.json"), UNetConfiguration.self))
        vae = Autoencoder(configuration: try loadJSON(configDir.appending(path: "vae.json"), AutoencoderConfiguration.self))
        // Placeholders until everything is initialised; filled right below.
        unetTargets = [:]; clipLTargets = [:]; clipGTargets = [:]
        let betas0 = MLXArray.linspace(sqrt(Float(0.00085)), sqrt(Float(0.012)), count: 1000).square()
        sigmas = DiscreteSigmas(table: ((1 - cumprod(1 - betas0)) / cumprod(1 - betas0)).sqrt().asArray(Float.self))
        tokenizer = try loadTokenizer(configDir: configDir)

        let unetKeys = try Self.load(try componentArrays(.unet), unet, unetRemap, dType)
        let clipLKeys: [String], clipGKeys: [String]
        (_clipL, clipLKeys, _clipG, clipGKeys) = try makeTextEncoders()
        _ = try Self.load(try componentArrays(.vae), vae, vaeRemap, vaeDType)
        eval(unet, _clipL!, _clipG!, vae)

        unetTargets = Self.loraTargets(diffusersKeys: unetKeys, remap: unetRemap, prefix: "lora_unet_", sgm: true)
        clipLTargets = Self.loraTargets(diffusersKeys: clipLKeys, remap: clipRemap, prefix: "lora_te1_", sgm: false)
        clipGTargets = Self.loraTargets(diffusersKeys: clipGKeys, remap: clipRemap, prefix: "lora_te2_", sgm: false)
        for (component, keys, remap) in [
            (SDXLComponent.unet, unetKeys, unetRemap), (.clipL, clipLKeys, clipRemap), (.clipG, clipGKeys, clipRemap),
        ] as [(SDXLComponent, [String], (String, MLXArray) -> [(String, MLXArray)])] {
            let dummy = MLXArray.zeros([2, 2])
            for k in keys where k.hasSuffix(".weight") {
                for (i, mapped) in remap(k, dummy).enumerated() {
                    weightSource["\(component.rawValue)|\(mapped.0)"] = (component, k, i)
                }
            }
        }
        if let dump = ProcessInfo.processInfo.environment["COMFY_SWIFT_DUMP_LORA_MAP"] {
            let map = unetTargets.mapValues { $0.map(\.key) }
            if let d = try? JSONSerialization.data(withJSONObject: map, options: [.sortedKeys]) {
                try? d.write(to: URL(fileURLWithPath: dump))
            }
        }

    }

    // MARK: Text

    private func tokens(_ text: String, padWithEnd: Bool) -> [Int32] {
        var t = tokenizer.tokenize(text: text)
        let pad: Int32 = padWithEnd ? Int32(tokenizer.eosToken) : 0
        while t.count < 77 { t.append(pad) }
        return t
    }

    public func encode(_ text: String, clipLayer: Int? = nil) throws -> SDXLConditioning {
        let key = clipLayer.map { "\($0)|" + text } ?? text
        if let c = textCache[key] { return c }
        // ComfyUI-compatible: (word:1.2) weights and prompts longer than 77 tokens (chunks of 77)
        let l = encodeWeighted(text, model: try clipL, padWithEnd: true, layer: clipLayer)
        let g = encodeWeighted(text, model: try clipG, padWithEnd: false, layer: clipLayer)
        let n = min(l.context.dim(1), g.context.dim(1))
        let ctx = concatenated([l.context[0..., ..<n], g.context[0..., ..<n]], axis: -1)
        eval(ctx, g.pooled)
        let c = SDXLConditioning(context: ctx, pooled: g.pooled, text: text)
        if textCache.count > 64 { textCache.removeAll() }
        textCache[key] = c
        return c
    }

    // MARK: Sampling

    /// What a UNet call gets besides latent, time and text; every combination is compiled once.
    struct StepLayout: Hashable {
        struct Adapter: Hashable { let scaling: IPAdapterPatch.Scaling; let modules: [Int] }
        var cfg: Bool
        var control = false
        var lora = false
        var adapters: [Adapter] = []
    }

    func resetCompiledSteps() { compiledSteps = [:] }

    /// Inputs: latent (fp16), time, context, pooled, time ids, cfg scale; then 9 + 1 ControlNet residuals, the strengths of the
    /// scheduled LoRAs and per IP-Adapter its layer weights and key/value pairs. Result: eps (fp32), CFG-combined if `cfg`.
    private func unetStep(_ layout: StepLayout) -> ([MLXArray]) -> [MLXArray] {
        if let s = compiledSteps[layout] { return s }
        let unet = self.unet
        let f: ([MLXArray]) -> [MLXArray] = { a in
            var rest = a[6...]
            func take(_ n: Int) -> [MLXArray] { defer { rest = rest.dropFirst(n) }; return Array(rest.prefix(n)) }
            var control: (down: [MLXArray], mid: MLXArray)?
            if layout.control { let r = take(10); control = (Array(r[0 ..< 9]), r[9]) }
            let scales = layout.lora ? take(1)[0] : nil
            let adapters = layout.adapters.map { l in
                let weights = take(1)[0]
                let kv = l.modules.map { m -> (Int, (k: MLXArray, v: MLXArray)) in let p = take(2); return (m, (p[0], p[1])) }
                return UNetAdapters.Attention(scaling: l.scaling, kv: Dictionary(uniqueKeysWithValues: kv), weights: weights)
            }
            return UNetAdapters.with(attentions: adapters, loraScales: scales) {
                let x = layout.cfg ? concatenated([a[0], a[0]], axis: 0) : a[0]
                let eps = unet(x, timestep: a[1], encoderX: a[2], textTime: (a[3], a[4]), control: control).asType(.float32)
                if !layout.cfg { return [eps] }
                let (epsCond, epsUncond) = eps.split()
                return [epsUncond + a[5] * (epsCond - epsUncond)]
            }
        }
        // the Neural Engine path evaluates inside the UNet, which a compiled graph cannot do
        let s = UNetAne.enabled ? f : compile(inputs: [unet], outputs: [], f)
        compiledSteps[layout] = s
        return s
    }

    /// The sigma curve ComfyUI's KSampler would use (denoise < 1 keeps only the tail).
    public func sigmaCurve(_ o: SampleOptions) throws -> [Double] {
        if let s = o.sigmasOverride { return s }
        guard o.denoise > 0 else { return [] }
        func make(_ steps: Int) throws -> [Double] {
            try SamplerCatalog.kSamplerCurve(o.sampler, steps: steps) { try sigmas.schedule(o.scheduler, steps: $0) }
        }
        if o.denoise >= 0.9999 { return try make(o.steps) }
        let full = try make(Int(Double(o.steps) / o.denoise))
        return Array(full.suffix(o.steps + 1))
    }

    /// Samples from `latent` (zeros for text-to-image). `progress(step, total)` returns false to stop.
    /// `preview` receives the current x0 prediction after each step (model latent space).
    public func sample(
        positive: SDXLConditioning, negative: SDXLConditioning, latent: SDXLLatent, options o: SampleOptions,
        progress: (Int, Int) -> Bool, preview: ((MLXArray) -> Void)? = nil
    ) throws -> SDXLLatent {
        let width = latent.width, height = latent.height, batch = latent.batch
        let baseCurve = try sigmaCurve(o)
        let curve = o.upscaleMask?.refinedCurve(baseCurve) ?? baseCurve
        if curve.count < 2 { return latent }
        let wantsUncond = SamplerCatalog.needsUncond(o.sampler)
        let useCFG = o.cfg != 1 || wantsUncond
        // CFG++ samplers need both predictions on their own
        let sequential = useCFG && (policy.sequentialCFG || wantsUncond)
        if policy.unloadTextEncoders { unloadTextEncoders() }

        let batched = useCFG && !sequential
        // Different prompt lengths (77·n): repeat both to a common length; attention over repeated tokens is unchanged
        func lcm(_ a: Int, _ b: Int) -> Int { var x = a, y = b; while y != 0 { (x, y) = (y, x % y) }; return a / x * b }
        let common = lcm(positive.context.dim(1), negative.context.dim(1))
        let posCtx = positive.context.dim(1) == common ? positive.context
            : tiled(positive.context, repetitions: [1, common / positive.context.dim(1), 1])
        let negCtx = negative.context.dim(1) == common ? negative.context
            : tiled(negative.context, repetitions: [1, common / negative.context.dim(1), 1])
        let ctx = batched ? concatenated([posCtx, negCtx], axis: 0) : positive.context
        let pooled = batched ? concatenated([positive.pooled, negative.pooled], axis: 0) : positive.pooled
        let timeIds = MLXArray(converting: [Double(height), Double(width), 0, 0, Double(height), Double(width)])
            .reshaped(1, -1).asType(dType)
        let timeIdsB = batched ? repeated(timeIds, count: 2, axis: 0) : timeIds
        let cfgArr = MLXArray(o.cfg)

        MLXRandom.seed(o.seed)
        let startNoise = MLXRandom.normal([batch, height / 8, width / 8, 4])
        var results: [MLXArray] = []
        let total = (curve.count - 1) * batch
        var done = 0
        let sigmas = self.sigmas
        let stepsPerImage = curve.count - 1
        func percentToSigma(_ p: Double) -> Double { sigmas.sigma((1 - p) * 999) }

        let controls = positive.controls.isEmpty ? negative.controls : positive.controls

        for b in 0 ..< batch {
            // control features and image tokens do not change over the steps
            let conditions = controls.map { $0.net.embed($0.prepared(index: b, width: width, height: height)) }
            let adapters = o.ipAdapters.map { $0.prepared(index: b) }

            /// One UNet evaluation; `half`: 0 positive, 1 negative, nil both in one batch
            func unetEval(_ xIn: MLXArray, sigma s: Double, context: MLXArray, pooled: MLXArray, half: Int?) -> MLXArray {
                let percent = Double(done - b * stepsPerImage) / Double(max(stepsPerImage - 1, 1))
                let t = Float(sigmas.timestep(s)), both = half == nil
                let tArr = MLXArray(both ? [t, t] : [t]).asType(dType)
                var inputs = [xIn, tArr, context, pooled, both ? timeIdsB : timeIds, cfgArr]
                var layout = StepLayout(cfg: both)

                var residuals: [MLXArray] = []
                for (c, condition) in zip(controls, conditions) {
                    let strength = c.timing.strength(percent: percent, sigma: s, percentToSigma: percentToSigma)
                    if abs(strength) <= 1e-6 { continue }
                    let r = c.net.residuals(latent: both ? concatenated([xIn, xIn], axis: 0) : xIn, timestep: tArr, context: context, pooled: pooled,
                                            timeIds: both ? timeIdsB : timeIds, condition: condition, types: c.types, strength: Float(strength))
                    residuals = residuals.isEmpty ? r : zip(residuals, r).map { $0 + $1 }
                    eval(residuals)
                }
                if !residuals.isEmpty { layout.control = true; inputs += residuals }

                if !scheduledLoRAs.isEmpty {
                    layout.lora = true
                    inputs.append(MLXArray(scheduledLoRAs.map { Float($0.schedule?.strength(at: percent) ?? 0) * $0.strength }))
                }
                for a in adapters {
                    let factor = a.patch.timing.strength(percent: percent, sigma: s, percentToSigma: percentToSigma)
                    if abs(factor) <= 1e-6 || a.modules.isEmpty { continue }
                    layout.adapters.append(.init(scaling: a.patch.scaling, modules: a.modules))
                    inputs.append(MLXArray(a.weights.map { $0 * Float(factor) }))
                    for (k, v) in a.kv {
                        inputs += half.map { [k[$0 ..< $0 + 1], v[$0 ..< $0 + 1]] } ?? [k, v]
                    }
                }
                return unetStep(layout)(inputs)[0]
            }

            let original = latent.samples[b ..< b + 1].asType(.float32)
            let noise0 = o.addNoise ? startNoise[b ..< b + 1] : MLXArray.zeros(startNoise[b ..< b + 1].shape)
            var x0 = original + noise0 * Float(curve[0])
            let shape = x0.shape
            // Inpainting (ComfyUI KSamplerX0Inpaint): outside the mask the model sees the noised original
            // and its prediction is pinned to the original.
            let upscale = o.upscaleMask?.image(b, channelFirst: false)
            let mask = latent.noiseMask?.asType(.float32)
            if let mask { x0 = x0 * mask + (original + noise0 * Float(curve[0])) * (1 - mask) }
            // Differential Diffusion (ComfyUI): mask >= (t − t_to) / (t_from − t_to), blended by strength
            let tsFrom = Double(sigmas.timestep(curve[0]))
            let tsTo = Double(sigmas.timestep(max(curve.last ?? 0, sigmas.sigmaMin)))
            func maskAt(_ s: Double) -> MLXArray? {
                if let upscale { return UpscaleDenoise.active(upscale, sigma: s, curve: baseCurve) }
                guard let mask, let strength = o.differential, tsFrom != tsTo else { return mask }
                let threshold = Float((Double(sigmas.timestep(s)) - tsTo) / (tsFrom - tsTo))
                let binary = (mask .>= threshold).asType(.float32)
                return strength < 1 ? Float(strength) * binary + Float(1 - strength) * mask : binary
            }
            var lastUncond: MLXArray?
            let samplerModel = SamplerModel(
                sigmaMin: sigmas.sigmaMin, sigmaMax: sigmas.sigmaMax, percentToSigma: { sigmas.sigma((1 - $0) * 999) },
                spatialAxes: [1, 2], uncond: { lastUncond })
            let out = try runSampler(
                o.sampler, x: x0, sigmas: curve,
                denoise: { xRaw, s in
                    if RunCancellation.requested { return xRaw }
                    let mask = maskAt(s)
                    let x = mask.map { xRaw * $0 + (original + noise0 * Float(s)) * (1 - $0) } ?? xRaw
                    let xIn = (x * Float(1 / sqrt(s * s + 1))).asType(self.dType)
                    let eps: MLXArray
                    if sequential {
                        // Two single passes: half the activation memory of one batch of two
                        let epsC = unetEval(xIn, sigma: s, context: positive.context, pooled: positive.pooled, half: 0)
                        eval(epsC)
                        if RunCancellation.requested { return xRaw }
                        let epsU = unetEval(xIn, sigma: s, context: negative.context, pooled: negative.pooled, half: 1)
                        eps = epsU + cfgArr * (epsC - epsU)
                        if wantsUncond {
                            let u = x - epsU * Float(s)
                            lastUncond = mask.map { u * $0 + original * (1 - $0) } ?? u
                        }
                    } else {
                        eps = unetEval(xIn, sigma: s, context: ctx, pooled: pooled, half: batched ? nil : 0)
                    }
                    let den = x - eps * Float(s)
                    return mask.map { den * $0 + original * (1 - $0) } ?? den
                },
                noise: { MLXRandom.normal(shape) },
                step: { _, den in
                    try RunCancellation.check()
                    done += 1
                    if let preview { preview(den) }
                    if !progress(done, total) { throw SDXLError.interrupted }
                }, model: samplerModel)
            results.append(out)
        }
        Memory.clearCache()
        var result = latent  // keeps inpaint metadata (mask, crop, composite) for decoding
        result.samples = concatenated(results, axis: 0)
        return result
    }

    /// Fast RGB preview of a latent (ComfyUI latent2rgb factors for SDXL); uint8 [H/8, W/8, 3].
    public static func previewRGB(_ latent: MLXArray) -> MLXArray {
        let factors = MLXArray([0.3651, 0.4232, 0.4341, -0.2533, -0.0042, 0.1068,
                                0.1076, 0.1111, -0.0362, -0.3165, -0.2492, -0.2188] as [Float], [4, 3])
        let bias = MLXArray([0.1084, -0.0175, -0.0011] as [Float])
        let rgb = matmul(latent[0].asType(.float32), factors) + bias
        return (clip((rgb + 1) / 2, min: 0, max: 1) * 255).round().asType(.uint8)
    }

    // MARK: VAE

    /// Encodes images (uint8 [B,H,W,3]) to latents. Like ComfyUI, crops to a multiple of 8.
    public func encodeImages(_ images: SDXLImages) -> SDXLLatent {
        let w = images.width / 8 * 8, h = images.height / 8 * 8
        let x0 = (images.width % 8) / 2, y0 = (images.height % 8) / 2
        var outs: [MLXArray] = []
        for b in 0 ..< images.count {
            let px = images.pixels[b ..< b + 1, y0 ..< y0 + h, x0 ..< x0 + w].asType(vaeDType) / 127.5 - 1
            let (mean, _) = vae.encode(px)
            eval(mean)
            outs.append(mean.asType(.float32))
            Memory.clearCache()
        }
        return SDXLLatent(samples: concatenated(outs, axis: 0))
    }

    public func decode(_ latent: SDXLLatent, tiled: Bool? = nil, tilePixels: Int = 512, overlapPixels: Int = 128) -> SDXLImages {
        let useTiles = tiled ?? (latent.width * latent.height > policy.tiledDecodeAbovePixels)
        // The sampler's cached buffers are not needed for decoding; free them before the decoder's peak.
        Memory.clearCache()
        var images: [MLXArray] = []
        for b in 0 ..< latent.batch {
            let z = latent.samples[b ..< b + 1].asType(vaeDType)
            var img = useTiles ? decodeTiled(z, tile: max(16, tilePixels / 8), overlap: max(0, overlapPixels / 8)) : vae.decode(z)
            img = clip(img / 2 + 0.5, min: 0, max: 1)
            let raster = (img * 255).round().asType(.uint8)
            eval(raster)
            images.append(raster)
            Memory.clearCache()
        }
        var out = SDXLImages(pixels: concatenated(images, axis: 0))
        if let c = latent.decodeCrop {
            out = SDXLImages(pixels: out.pixels[0..., c.y ..< c.y + c.height, c.x ..< c.x + c.width, 0...])
        }
        if let comp = latent.composite, comp.source.width == out.width, comp.source.height == out.height {
            // SDMLX pixel composite: only the masked area comes from the new image
            let m = comp.mask.reshaped(1, out.height, out.width, 1).asType(.float32)
            let mixed = out.pixels.asType(.float32) * m + comp.source.pixels.asType(.float32) * (1 - m)
            out = SDXLImages(pixels: mixed.round().asType(.uint8))
        }
        return out
    }

    /// Decodes in overlapping 64×64 latent tiles (512 px) and blends the seams (like ComfyUI's tiled decode).
    func decodeTiled(_ z: MLXArray, tile: Int = 64, overlap: Int = 16) -> MLXArray {
        decodeLatentTiled(z, tile: tile, overlap: overlap) { vae.decode($0) }
    }
}

// MARK: - PNG / JPEG writing

public enum PNGWriter {
    static func cgImage(_ pixels: MLXArray) -> CGImage { Image(pixels).asCGImage() }

    public static func png(_ images: SDXLImages, index: Int, text: [String: String]) throws -> Data {
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else {
            throw ImageError.failedToSave
        }
        if let alpha = images.alpha {
            CGImageDestinationAddImage(dest, try transparent(concatenated([images.pixels[index], alpha[index]], axis: -1)), nil)
        } else {
            CGImageDestinationAddImage(dest, cgImage(images.pixels[index]), nil)
        }
        if !CGImageDestinationFinalize(dest) { throw ImageError.failedToSave }
        if text.isEmpty { return try imageOnlyPNG(data as Data) }
        return insertText(into: data as Data, text: text)
    }

    /// ImageIO can add EXIF even to a newly rendered raster. Copy only the image,
    /// transparency and color information, preserving compressed pixels and CRCs.
    private static func imageOnlyPNG(_ png: Data) throws -> Data {
        let keep: Set<String> = ["IHDR", "PLTE", "IDAT", "IEND", "tRNS", "sRGB", "iCCP", "cHRM", "gAMA"]
        var result = Data(png.prefix(8))
        result.reserveCapacity(png.count)
        var offset = 8
        while offset + 12 <= png.count {
            let length = png.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset, as: UInt32.self).bigEndian }
            let end = offset + 12 + Int(length)
            guard end <= png.count else { throw ImageError.failedToSave }
            let type = String(decoding: png[(offset + 4)..<(offset + 8)], as: UTF8.self)
            if keep.contains(type) { result.append(png[offset..<end]) }
            if type == "IEND" { return result }
            offset = end
        }
        throw ImageError.failedToSave
    }

    /// uint8 [H, W, 4] with straight (not premultiplied) alpha, like ComfyUI's RGBA files
    private static func transparent(_ rgba: MLXArray) throws -> CGImage {
        let h = rgba.dim(0), w = rgba.dim(1)
        guard let provider = CGDataProvider(data: Data(rgba.asArray(UInt8.self)) as CFData),
              let image = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                                  space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { throw ImageError.failedToSave }
        return image
    }

    /// JPEG of a uint8 [H,W,3] raster (used for live previews).
    public static func jpeg(_ pixels: MLXArray, quality: Double = 0.8) -> Data? {
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(dest, cgImage(pixels), [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        return CGImageDestinationFinalize(dest) ? data as Data : nil
    }

    /// Inserts tEXt chunks right after IHDR (ComfyUI reads "prompt" and "workflow" from there).
    static func insertText(into png: Data, text: [String: String]) -> Data {
        let bytes = [UInt8](png)
        guard bytes.count > 33 else { return png }
        let ihdrEnd = 8 + 4 + 4 + 13 + 4  // signature + length + type + data + crc
        var out = Array(bytes[0 ..< ihdrEnd])
        for (k, v) in text.sorted(by: { $0.key < $1.key }) {
            let body = Array("tEXt".utf8) + Array(k.utf8) + [0] + Array(v.utf8)
            let len = UInt32(body.count - 4)
            out += withUnsafeBytes(of: len.bigEndian, Array.init)
            out += body
            out += withUnsafeBytes(of: crc32(body).bigEndian, Array.init)
        }
        out += bytes[ihdrEnd...]
        return Data(out)
    }

    private static let table: [UInt32] = (0 ..< 256).map { n -> UInt32 in
        var c = UInt32(n)
        for _ in 0 ..< 8 { c = (c & 1) != 0 ? 0xEDB8_8320 ^ (c >> 1) : c >> 1 }
        return c
    }

    static func crc32(_ data: [UInt8]) -> UInt32 {
        var c: UInt32 = 0xFFFF_FFFF
        for b in data { c = table[Int((c ^ UInt32(b)) & 0xFF)] ^ (c >> 8) }
        return c ^ 0xFFFF_FFFF
    }
}

/// Decodes an NHWC latent [1, h, w, C] in overlapping tiles (factor 8), blending the seams with linear ramps.
func decodeLatentTiled(_ z: MLXArray, tile: Int = 64, overlap: Int = 16, decode: (MLXArray) -> MLXArray) -> MLXArray {
    let h = z.dim(1), w = z.dim(2)
    let tile = max(1, tile)
    let overlap = min(max(0, overlap), tile - 1)
    let stride = tile - overlap
    func starts(_ n: Int) -> [Int] {
        if n <= tile { return [0] }
        var s = Array(Swift.stride(from: 0, to: n - tile, by: stride))
        s.append(n - tile)
        return s
    }
    var out = MLXArray.zeros([1, h * 8, w * 8, 3])
    var weight = MLXArray.zeros([1, h * 8, w * 8, 1])
    let feather = overlap * 8
    for y in starts(h) {
        for x in starts(w) {
            let th = min(tile, h), tw = min(tile, w)
            let piece = decode(z[0..., y ..< y + th, x ..< x + tw]).asType(.float32)
            // Linear ramps on edges that touch another tile
            func ramp(_ n: Int, _ lowEdge: Bool, _ highEdge: Bool) -> MLXArray {
                let i = MLXArray(0 ..< n).asType(.float32)
                var r = MLXArray.ones([n])
                if lowEdge { r = minimum(r, (i + 1) / Float(feather)) }
                if highEdge { r = minimum(r, (Float(n) - i) / Float(feather)) }
                return r
            }
            let ry = ramp(th * 8, y > 0, y + th < h).reshaped(1, th * 8, 1, 1)
            let rx = ramp(tw * 8, x > 0, x + tw < w).reshaped(1, 1, tw * 8, 1)
            let m = ry * rx
            let py = y * 8, px = x * 8
            out[0..., py ..< py + th * 8, px ..< px + tw * 8, 0...] =
                out[0..., py ..< py + th * 8, px ..< px + tw * 8, 0...] + piece * m
            weight[0..., py ..< py + th * 8, px ..< px + tw * 8, 0...] =
                weight[0..., py ..< py + th * 8, px ..< px + tw * 8, 0...] + m
            eval(out, weight)
            Memory.clearCache()
        }
    }
    return out / maximum(weight, 1e-6)
}
