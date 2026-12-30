import ComfyStorage
// Matrix multiplications on the Apple Neural Engine through Core ML (approach as in Draw Things / ccv): a tiny Core ML
// program per shape (written in Swift, see AneProgram) takes int8 weights [N, K] and the activations [M, K] as inputs
// (nothing baked in) and returns fp16 [M, N]. Per-row weight scales (and per-token activation scales in int8 mode) are
// applied on the GPU afterwards. Buffers are IOSurface-backed pixel buffers, so Core ML reads and writes them in place.
//
// AneSplit runs part of the output rows of one or more linears that share an input on the Neural Engine while the
// GPU computes the remaining rows at the same time.

import CoreML
import CoreVideo
import Foundation
import MLX
import MLXNN

public enum AneConfig {
    /// Share of the output rows given to the Neural Engine (0 = off). COMFYSWIFT_ANE=0.5 overrides;
    /// default: on for M1–M4 (the ANE is about as fast as the GPU there), off for M5 and later.
    public static let fraction: Double = {
        if let v = ProcessInfo.processInfo.environment["COMFYSWIFT_ANE"], let f = Double(v) { return max(0, min(1, f)) }
        let chip = chipName()
        if chip.contains("Virtual") || chip.isEmpty { return 0 }
        for gen in ["M1", "M2", "M3", "M4"] where chip.contains("Apple \(gen)") { return 0.5 }
        return 0
    }()
    /// Share for projections with a long reduction (attention output, MLP down); COMFYSWIFT_ANE_DOWN overrides.
    public static let downFraction: Double = {
        if let v = ProcessInfo.processInfo.environment["COMFYSWIFT_ANE_DOWN"], let f = Double(v) { return max(0, min(1, f)) }
        return fraction * 0.8
    }()
    public static let mode = AneProgram.Mode(rawValue: ProcessInfo.processInfo.environment["COMFYSWIFT_ANE_MODE"] ?? "w") ?? .w
    public static var enabled: Bool { fraction > 0 }
    public static let cacheDir: URL = AppDataPaths.server?.ane ?? FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("ComfyUI-S/ane", isDirectory: true)
    public static func chipName() -> String {
        var size = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        var buf = [CChar](repeating: 0, count: max(size, 1))
        sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0)
        return String(cString: buf)
    }
}

/// One loaded program per (n, k, m, mode); weights are inputs, so layers of the same shape share it.
final class AneModelCache: @unchecked Sendable {
    static let shared = AneModelCache()
    private var models: [String: MLModel] = [:]
    private let lock = NSLock()
    func model(n: Int, k: Int, m: Int, mode: AneProgram.Mode) throws -> MLModel {
        let key = "\(n)x\(k)x\(m)\(mode.rawValue)"
        lock.lock(); defer { lock.unlock() }
        if let mdl = models[key] { return mdl }
        let url = try AneProgram.compiledModel(n: n, k: k, m: m, mode: mode, in: AneConfig.cacheDir)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        let mdl = try MLModel(contentsOf: url, configuration: cfg)
        models[key] = mdl
        return mdl
    }
    func clear() { lock.lock(); models = [:]; lock.unlock() }
}

/// Only activations are scratch space. Each layer retains its own weights and scales.
/// Weak entries let old token sizes disappear as the last split is replaced.
private final class AneBuffers {
    let input: CVPixelBuffer
    let output: CVPixelBuffer
    let lock = NSLock()

    private static let poolLock = NSLock()
    nonisolated(unsafe) private static let pool = NSMapTable<NSString, AneBuffers>.strongToWeakObjects()

    private init(n: Int, k: Int, m: Int, mode: AneProgram.Mode) throws {
        input = try AneLinear.surface(width: k, height: m, int8: mode == .q)
        output = try AneLinear.surface(width: n, height: m, int8: false)
    }

    static func acquire(n: Int, k: Int, m: Int, mode: AneProgram.Mode, shared: Bool) throws -> AneBuffers {
        guard shared else { return try AneBuffers(n: n, k: k, m: m, mode: mode) }
        let key = "\(n)x\(k)x\(m)\(mode.rawValue)" as NSString
        poolLock.lock(); defer { poolLock.unlock() }
        if let buffers = pool.object(forKey: key) { return buffers }
        let buffers = try AneBuffers(n: n, k: k, m: m, mode: mode)
        pool.setObject(buffers, forKey: key)
        return buffers
    }
}

public final class AneLinear {
    let model: MLModel
    let n: Int, k: Int, m: Int
    let mode: AneProgram.Mode
    let w: MLMultiArray, x: MLMultiArray, out: MLMultiArray
    private let buffers: AneBuffers
    private var xBuffer: CVPixelBuffer { buffers.input }
    private var outBuffer: CVPixelBuffer { buffers.output }
    /// [1, N] FP32 factor that turns the program output into x·Wᵀ (int8 mode: still times the per-token scale).
    let weightScale: MLXArray
    let options = MLPredictionOptions()
    let features: MLDictionaryFeatureProvider

    static func surface(width: Int, height: Int, int8: Bool) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [:], kCVPixelBufferMetalCompatibilityKey as String: true]
        CVPixelBufferCreate(nil, width, height, int8 ? kCVPixelFormatType_OneComponent8 : kCVPixelFormatType_OneComponent16Half,
                            attrs as CFDictionary, &pb)
        guard let pb, CVPixelBufferGetBytesPerRow(pb) == width * (int8 ? 1 : 2) else {
            throw SDXLError.unsupported("Neural Engine: buffer \(width)×\(height) has no packed rows")
        }
        return pb
    }

    /// `weight` [N, K] (any float dtype); `m` = token count the program is built for (inputs are padded to it).
    public convenience init(weight: MLXArray, m: Int, mode: AneProgram.Mode = AneConfig.mode) throws {
        // Direct clients can call load and run separately, so they need private storage.
        try self.init(weight: weight, m: m, mode: mode, shared: false)
    }

    fileprivate init(weight: MLXArray, m: Int, mode: AneProgram.Mode, shared: Bool) throws {
        let n = weight.dim(0), k = weight.dim(1)
        self.n = n; self.k = k; self.m = m; self.mode = mode
        model = try AneModelCache.shared.model(n: n, k: k, m: m, mode: mode)
        let c = AneProgram.weightScale(k: k, mode: mode)
        let wf = weight.asType(.float32)
        let wBuf: CVPixelBuffer
        if mode == .h {
            weightScale = MLXArray.ones([1, n], dtype: .float32)
            let wh = weight.asType(.float16)
            eval(wh)
            wBuf = try Self.surface(width: k, height: n, int8: false)
            CVPixelBufferLockBaseAddress(wBuf, [])
            wh.asData(access: .copy).data.withUnsafeBytes { CVPixelBufferGetBaseAddress(wBuf)!.copyMemory(from: $0.baseAddress!, byteCount: n * k * 2) }
            CVPixelBufferUnlockBaseAddress(wBuf, [])
        } else {
            // int8 per output row; the program multiplies by c (and by c again for int8 activations)
            let sw = maximum(abs(wf).max(axis: -1, keepDims: true), MLXArray(Float(1e-8))) / 127
            let wq = clip(round(wf / sw), min: -127, max: 127).asType(.int8)
            let factor = mode == .q ? Float(1 / (c * c)) : Float(1 / c)
            weightScale = (sw.reshaped(1, n) * factor).asType(.float32)
            eval(wq, weightScale)
            wBuf = try Self.surface(width: k, height: n, int8: true)
            CVPixelBufferLockBaseAddress(wBuf, [])
            wq.asData(access: .copy).data.withUnsafeBytes { CVPixelBufferGetBaseAddress(wBuf)!.copyMemory(from: $0.baseAddress!, byteCount: n * k) }
            CVPixelBufferUnlockBaseAddress(wBuf, [])
        }
        w = MLMultiArray(pixelBuffer: wBuf, shape: [1, 1, NSNumber(value: n), NSNumber(value: k)])
        let scratch = try AneBuffers.acquire(n: n, k: k, m: m, mode: mode, shared: shared)
        buffers = scratch
        x = MLMultiArray(pixelBuffer: scratch.input, shape: [1, 1, NSNumber(value: m), NSNumber(value: k)])
        out = MLMultiArray(pixelBuffer: scratch.output, shape: [1, 1, NSNumber(value: m), NSNumber(value: n)])
        options.outputBackings = ["mm": out]
        features = try MLDictionaryFeatureProvider(dictionary: ["w": MLFeatureValue(multiArray: w), "x": MLFeatureValue(multiArray: x)])
    }

    /// Per-token int8 activations [M, K] (padded tokens are zero) and their scales [T, 1].
    public static func quantizeActivations(_ a: MLXArray, m: Int) -> (MLXArray, MLXArray) {
        let t = a.dim(0)
        let af = a.asType(.float32)
        let sx = maximum(abs(af).max(axis: -1, keepDims: true), MLXArray(Float(1e-8))) / 127
        var q = clip(round(af / sx), min: -127, max: 127).asType(.int8)
        if m > t { q = concatenated([q, MLXArray.zeros([m - t, a.dim(1)], dtype: .int8)], axis: 0) }
        return (q, sx)
    }

    /// Activations for this program: (bytes source [M, K], per-token scale or nil). Not yet evaluated.
    func prepare(_ a: MLXArray, limit: Float = 64) -> (MLXArray, MLXArray?) {
        let t = a.dim(0)
        if mode == .q { let (q, s) = Self.quantizeActivations(a, m: m); return (q, s) }
        // Normalize per token before the FP16 matmul and undo the scale in FP32.
        let af = a.asType(.float32)
        let sx = maximum(abs(af).max(axis: -1, keepDims: true), MLXArray(Float(1e-6))) / limit
        var h = (af / sx).asType(.float16)
        if m > t { h = concatenated([h, MLXArray.zeros([m - t, k], dtype: .float16)], axis: 0) }
        return (h, sx)
    }

    /// Hold the lease through prediction and the copy into MLX-owned output memory.
    fileprivate func predict(_ src: MLXArray) throws -> MLXArray {
        buffers.lock.lock(); defer { buffers.lock.unlock() }
        load(src)
        return try run()
    }

    /// Copies prepared activations (contiguous, evaluated) into the shared input buffer.
    public func load(_ q: MLXArray) {
        CVPixelBufferLockBaseAddress(xBuffer, [])
        let bytes = k * m * (mode == .q ? 1 : 2)
        q.asData(access: .noCopyIfContiguous).data.withUnsafeBytes {
            CVPixelBufferGetBaseAddress(xBuffer)!.copyMemory(from: $0.baseAddress!, byteCount: min($0.count, bytes))
        }
        CVPixelBufferUnlockBaseAddress(xBuffer, [])
    }

    /// Runs the program on the loaded activations; returns fp16 [M, N] before scaling.
    public func run() throws -> MLXArray {
        _ = try model.prediction(from: features, options: options)
        CVPixelBufferLockBaseAddress(outBuffer, .readOnly)
        let raw = UnsafeRawBufferPointer(start: CVPixelBufferGetBaseAddress(outBuffer)!, count: n * m * 2)
        let y = MLXArray(raw, [m, n], type: Float16.self)
        CVPixelBufferUnlockBaseAddress(outBuffer, .readOnly)
        return y
    }
}

/// Several linears with the same input: the first `rows[i]` output rows of weight i run on the Neural Engine
/// (stacked into one program), the rest on the GPU, both at the same time.
public final class AneSplit {
    public let rows: [Int]
    let ane: AneLinear
    var activationLimit: Float = 64
    public let tokens: Int
    nonisolated(unsafe) public static var stats = [Double](repeating: 0, count: 4)  // prepare, wait, total, calls

    /// Rows for the ANE: `fraction` of `n`, rounded to 64.
    public static func aneRows(_ n: Int, fraction: Double = AneConfig.fraction) -> Int {
        min(n, max(0, Int((Double(n) * fraction / 64).rounded()) * 64))
    }

    public init(weights: [MLXArray], tokens: Int, fraction: Double = AneConfig.fraction,
                sharedBuffers: Bool = false) throws {
        rows = weights.map { Self.aneRows($0.dim(0), fraction: fraction) }
        self.tokens = tokens
        let m = (tokens + 63) / 64 * 64
        let stacked = concatenated(zip(weights, rows).map { $0.0[..<$0.1] }, axis: 0)
        ane = try AneLinear(weight: stacked, m: m, mode: AneConfig.mode, shared: sharedBuffers)
    }

    /// `x` [T, K]; `gpu(i, from)` computes rows `from...` of linear i on the GPU (x·W[from...]ᵀ + bias[from...]).
    /// `bias(i)` is the bias of linear i (or nil). Returns the full outputs [T, N_i].
    public func callAsFunction(_ x: MLXArray, gpu: (Int, Int) -> MLXArray?, bias: (Int) -> MLXArray?) throws -> [MLXArray] {
        let t0 = Date()
        let t = x.dim(0)
        let (src, sx) = ane.prepare(x, limit: activationLimit)
        if let sx { eval(src, sx) } else { eval(src) }
        let t1 = Date()
        // GPU rows queued first, then the Neural Engine runs on another thread
        let gpuParts = rows.indices.map { gpu($0, rows[$0]) }
        let pending = gpuParts.compactMap { $0 }
        if !pending.isEmpty { asyncEval(pending) }
        var y: MLXArray?, err: Error?
        let group = DispatchGroup()
        let ane = self.ane
        DispatchQueue.global(qos: .userInitiated).async(group: group) {
            do { y = try ane.predict(src) } catch { err = error }
        }
        group.wait()
        let t2 = Date()
        if let err { throw err }
        var full = y![..<t].asType(.float32) * ane.weightScale
        if let sx { full = full * sx }
        var outs: [MLXArray] = []
        var start = 0
        for i in rows.indices {
            var part = full[0..., start ..< start + rows[i]]
            if rows[i] > 0, let b = bias(i) { part = part + b[..<rows[i]].asType(.float32) }
            start += rows[i]
            let a = part.asType(x.dtype)
            if let g = gpuParts[i] { outs.append(rows[i] > 0 ? concatenated([a, g.asType(x.dtype)], axis: -1) : g) } else { outs.append(a) }
        }
        Self.stats[0] += t1.timeIntervalSince(t0); Self.stats[1] += t2.timeIntervalSince(t1)
        Self.stats[2] += Date().timeIntervalSince(t0); Self.stats[3] += 1
        return outs
    }
}

/// Neural Engine path for MOSS, Krea, FLUX Klein and opt-in dictionary models. Every large linear with
/// many tokens gets its own AneSplit, cached by name; rebuilt when the weight array or the token count changes.
public enum AneLinearCache {
    nonisolated(unsafe) static let standard = AneProjectionCache()
    static var dictionaryCache: AneProjectionCache? { dictionaries ? standard : nil }
    /// COMFYSWIFT_ANE_DIT=0 turns the generic path off.
    static let enabled = AneConfig.enabled && ProcessInfo.processInfo.environment["COMFYSWIFT_ANE_DIT"] != "0"

    /// The other weight-dictionary models (Z-Image, LTX …) only with COMFYSWIFT_ANE_DIT=1: Z-Image produced black output and increased memory use.
    /// Krea 2, FLUX Klein, Qwen 2.1 and MOSS have their own paths.
    static let dictionaries = enabled && ProcessInfo.processInfo.environment["COMFYSWIFT_ANE_DIT"] == "1"

    // Allow A/B tests against per-layer buffers. Krea and FLUX require sharing.
    static let shareBuffers = ProcessInfo.processInfo.environment["COMFYSWIFT_ANE_SHARED_BUFFERS"] != "0"

    public static func clear() { standard.entries = [:]; standard.failed = false; groups = [:]; AneModelCache.shared.clear() }
}

/// Krea and FLUX own their projections. Unloading the transformer also releases the ANE
/// weights, even when the server keeps the rest of the workflow in memory.
final class AneProjectionCache {
    struct Entry { let id: ObjectIdentifier; let tokens: Int; let split: AneSplit }
    var entries: [String: Entry] = [:]
    var failed = false {
        didSet {
            // A disabled model path must not keep partial multi-GB allocations.
            if model != nil && failed { entries.removeAll() }
        }
    }
    private let model: ImageANEPolicy?

    init(model: ImageANEPolicy? = nil) { self.model = model }

    /// Keep a model-local cache only as long as it fits. Check hardware before
    /// materializing lazy weights, so GPU-only runs retain their normal loader.
    static func prepared(_ current: AneProjectionCache?, for model: ImageANEPolicy,
                         policy: MemoryPolicy, materialize: () -> Void = {}) -> AneProjectionCache? {
        let eligible = AneLinearCache.enabled && AneLinearCache.shareBuffers
            && Device.defaultDevice().deviceType == .gpu && !Int8GPU.enabled
            && ProcessInfo.processInfo.environment["COMFYSWIFT_DEVICE"] != "cpu"
        let supported = model.supports(chip: AneConfig.chipName(), physical: ProcessInfo.processInfo.physicalMemory,
                                       enabled: eligible, lowMemory: policy.conserveMemory || policy.unloadTextEncoders)
        if supported {
            materialize()
            if model.fits(available: systemAvailableMemory(), cachedWeights: current?.weightBytes ?? 0) {
                if let current { return current }
                print("\(model.rawValue): GPU + Neural Engine (shared buffers)")
                return AneProjectionCache(model: model)
            }
        }
        if current != nil { print("\(model.rawValue): GPU (released Neural Engine buffers)") }
        return nil
    }

    var weightBytes: Int {
        entries.values.reduce(0) { total, entry in
            let a = entry.split.ane
            return total + a.n * a.k * (a.mode == .h ? 2 : 1)
        }
    }

    /// x [..., K]; `dense` builds the [N, K] weight once; `gpu(x2d, from)` computes rows from... on the GPU.
    func run(_ name: String, _ x: MLXArray, id: ObjectIdentifier, n: Int, k: Int,
             dense: () -> MLXArray, gpu: @escaping (MLXArray, Int) -> MLXArray) -> MLXArray? {
        guard AneLinearCache.enabled, !failed, x.dim(-1) == k, n >= 2048, k >= 2048 else { return nil }
        let t = x.size / k
        let dictionaries = AneLinearCache.dictionaries
        let shareBuffers = AneLinearCache.shareBuffers
        let guardedProjection = model == .krea2
            || (model != nil && (name.hasPrefix("single_blocks.") || name.hasPrefix("double_blocks.")))
            || (dictionaries && (name.hasPrefix("blocks.") || name.hasPrefix("transformer_blocks.")))
        // Long LTX videos have four times as many tokens after 2x spatial upsampling.
        // Split only independent projection rows. Attention still sees the entire sequence.
        if t > 16384, t % 4 == 0, t / 4 <= 16384, dictionaries, shareBuffers,
           name.hasPrefix("transformer_blocks.") {
            let flat = x.reshaped(t, k)
            var parts: [MLXArray] = []
            for start in stride(from: 0, to: t, by: t / 4) {
                guard let part = run(name, flat[start ..< start + t / 4], id: id,
                                     n: n, k: k, dense: dense, gpu: gpu) else { return nil }
                parts.append(part)
            }
            return concatenated(parts, axis: 0).reshaped(Array(x.shape.dropLast()) + [n])
        }
        guard t >= 1024, t <= 16384 else { return nil }
        let requested = k > n ? AneConfig.downFraction : AneConfig.fraction
        let fraction = model?.fraction(requested, rows: n) ?? requested
        guard fraction > 0 else { return nil }
        // Krea appends text to image tokens. Pad only the ANE scratch space so small
        // changes in prompt length do not rebuild all of the projection weights.
        let capacity = (model == .krea2 || dictionaries) && name.hasPrefix("blocks.") ? (t + 127) / 128 * 128 : t
        var entry = entries[name]
        if entry == nil || entry!.id != id || entry!.tokens != capacity {
            do {
                entry = Entry(id: id, tokens: capacity, split: try AneSplit(
                    weights: [dense()], tokens: capacity, fraction: fraction,
                    sharedBuffers: shareBuffers))
                // Large activations can overflow FP16 inside Core ML even when the final
                // rescaled output is finite. Leave extra headroom for these projections.
                if guardedProjection { entry?.split.activationLimit = 1 }
                entries[name] = entry
            } catch { print("Neural Engine off: \(error)"); failed = true; return nil }
        }
        let x2 = x.reshaped(t, k)
        do {
            let y = try entry!.split(x2, gpu: { _, from in from < n ? gpu(x2, from) : nil }, bias: { _ in nil })[0]
            if (model != nil || guardedProjection) && !isFinite(y).all().item(Bool.self) {
                print("ANE projection overflow, retrying on GPU: \(name)")
                return nil
            }
            return y.reshaped(Array(x.shape.dropLast()) + [n])
        } catch { print("Neural Engine off: \(error)"); failed = true; return nil }
    }
}

extension AneLinearCache {
    struct Group { let ids: [ObjectIdentifier]; let tokens: Int; let split: AneSplit }
    nonisolated(unsafe) static var groups: [String: Group] = [:]

    /// Several MLX Linear modules with the same input in one Neural Engine program (biases added, no LoRA).
    static func runModules(_ x: MLXArray, _ mods: [Linear]) -> [MLXArray]? {
        guard enabled, !standard.failed, let k = mods.first?.weight.dim(1), x.dim(-1) == k else { return nil }
        let t = x.size / k
        guard t >= 1024, t <= 16384, k >= 2048 else { return nil }
        let ids = mods.map { ObjectIdentifier($0.weight) }
        let key = ids.map { "\($0.hashValue)" }.joined(separator: "+")
        var g = groups[key]
        if g == nil || g!.tokens != t {
            do {
                g = Group(ids: ids, tokens: t, split: try AneSplit(
                    weights: mods.map(\.weight), tokens: t, sharedBuffers: shareBuffers))
                groups[key] = g
            } catch { print("Neural Engine off: \(error)"); standard.failed = true; return nil }
        }
        let x2 = x.reshaped(t, k)
        do {
            let outs = try g!.split(x2, gpu: { i, from in
                let w = mods[i].weight
                guard from < w.dim(0) else { return nil }
                var y = matmul(x2, w[from...].T)
                if let b = mods[i].bias { y = y + b[from...] }
                return y
            }, bias: { mods[$0].bias })
            return outs.map { $0.reshaped(Array(x.shape.dropLast()) + [$0.dim(-1)]) }
        } catch { print("Neural Engine off: \(error)"); standard.failed = true; return nil }
    }
}

extension StoredWeight {
    /// x·Wᵀ with part of the rows on the Neural Engine, or nil when not applicable.
    func aneLinear(_ x: MLXArray, _ name: String, cache: AneProjectionCache) -> MLXArray? {
        // Keep LTX text connectors on the GPU. Their weights are unloaded before denoising.
        if name.contains("transformer_1d_blocks.") { return nil }
        switch self {
        case .dense(let w):
            guard w.ndim == 2 else { return nil }
            return cache.run(name, x, id: ObjectIdentifier(w), n: w.dim(0), k: w.dim(1), dense: { w },
                                      gpu: { xx, from in matmul(xx, w[from...].T) })
        case .quantized(let p, let s, let b, let g, let bits, let shape):
            return cache.run(name, x, id: ObjectIdentifier(p), n: shape[0], k: shape[1],
                                      dense: { dequantized(p, scales: s, biases: b, groupSize: g, bits: bits) },
                                      gpu: { xx, from in quantizedMM(xx, p[from...], scales: s[from...], biases: b[from...], transpose: true, groupSize: g, bits: bits) })
        case .rotated(let base, let h):
            return base.aneLinear(Self.rotate(x, h), name, cache: cache)
        case .rowInt8:
            return nil  // M5 and later: the GPU does it
        case .lora(let base, let pairs):
            guard var y = base.aneLinear(x, name, cache: cache) else { return nil }
            for p in pairs { y = y + p.apply(x) }
            return y
        }
    }
}
