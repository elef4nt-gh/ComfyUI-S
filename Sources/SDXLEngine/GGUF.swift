// GGUF reader (as written by llama.cpp / ComfyUI-GGUF / city96 tools) for diffusion models and text encoders.
// Dense tensors load as MLX arrays. Q8_0 and IQ4_NL load as exact MLX 8-bit affine quantized weights
// (group size 32), so they stay compact and run through quantizedMM. Other formats are dequantized to BF16.

import Foundation
import MLX

public enum GGMLType: UInt32 {
    case f32 = 0, f16 = 1, q4_0 = 2, q4_1 = 3, q5_0 = 6, q5_1 = 7, q8_0 = 8, q8_1 = 9
    case q2_K = 10, q3_K = 11, q4_K = 12, q5_K = 13, q6_K = 14, q8_K = 15
    case iq4_nl = 20, bf16 = 30
}

/// A weight that is either dense or MLX-quantized ([out, in] logical shape).
public indirect enum StoredWeight {
    case dense(MLXArray)
    case quantized(packed: MLXArray, scales: MLXArray, biases: MLXArray, groupSize: Int, bits: Int, shape: [Int])
    /// ComfyUI ConvRot: the effective weight is base · Hᵀ in blocks of H's size along the input dimension.
    case rotated(StoredWeight, hadamard: MLXArray)
    /// 8-bit weight with one scale per output row: runs as int8 on the GPU's neural accelerators (Int8GPU).
    case rowInt8(StoredWeight, rowScale: MLXArray)
    /// Base weight plus run-time LoRA pairs.
    case lora(StoredWeight, [LoRAPair])

    public var shape: [Int] {
        switch self {
        case .dense(let a): return a.shape
        case .quantized(_, _, _, _, _, let s): return s
        case .rotated(let b, _): return b.shape
        case .rowInt8(let b, _): return b.shape
        case .lora(let b, _): return b.shape
        }
    }

    static func rotate(_ v: MLXArray, _ h: MLXArray) -> MLXArray {
        let s = h.dim(0)
        // one plain 2D GEMM (a broadcast batched matmul is several times slower in MLX)
        return matmul(v.reshaped(-1, s), h.asType(v.dtype)).reshaped(v.shape)
    }

    /// Some output rows of an int8 weight (for fused q/k/v)
    func int8Rows(_ r: Range<Int>) -> StoredWeight? {
        switch self {
        case .quantized(let p, let s, let b, let g, let bits, let shape):
            return .quantized(packed: p[r], scales: s[r], biases: b[r], groupSize: g, bits: bits, shape: [r.count, shape[1]])
        case .rowInt8(let base, let s): return base.int8Rows(r).map { .rowInt8($0, rowScale: s[r]) }
        case .rotated(let base, let h): return base.int8Rows(r).map { .rotated($0, hadamard: h) }
        default: return nil
        }
    }

    /// Materializes the weight (used while loading, one tensor at a time).
    public func evaluate() {
        switch self {
        case .dense(let a): eval(a)
        case .quantized(let p, let s, let b, _, _, _): eval(p, s, b)
        case .rotated(let b, let h): b.evaluate(); eval(h)
        case .rowInt8(let b, let s): b.evaluate(); eval(s)
        case .lora(let b, _): b.evaluate()
        }
    }

    /// x · Wᵀ
    public func linear(_ x: MLXArray) -> MLXArray {
        switch self {
        case .dense(let w): return matmul(x, w.T)
        case .quantized(let p, let s, let b, let g, let bits, _):
            return quantizedMM(x, p, scales: s, biases: b, transpose: true, groupSize: g, bits: bits)
        case .rotated(let base, let h):
            if let y = Int8GPU.linears(x, [self]) { return y[0] }
            // x·(W'·Hᵀ)ᵀ = (x·H)·W'ᵀ blockwise (H symmetric up to transpose)
            return base.linear(Self.rotate(x, h))
        case .rowInt8(let base, _):
            return Int8GPU.linears(x, [self])?[0] ?? base.linear(x)
        case .lora(let base, let pairs):
            var y = base.linear(x)
            for p in pairs { y = y + p.apply(x) }
            return y
        }
    }

    /// Dense copy in the given dtype (for embeddings, small tensors, convolutions).
    public func dense(_ dtype: DType = .bfloat16) -> MLXArray {
        switch self {
        case .dense(let w): return w.asType(dtype)
        case .quantized(let p, let s, let b, let g, let bits, _):
            return dequantized(p, scales: s, biases: b, groupSize: g, bits: bits).asType(dtype)
        case .rotated(let base, let h):
            return Self.rotate(base.dense(.float32), h.T).asType(dtype)
        case .rowInt8(let base, _):
            return base.dense(dtype)
        case .lora(let base, let pairs):
            var w = base.dense(.float32)
            for p in pairs { w = w + p.delta() }
            return w.asType(dtype)
        }
    }

    /// Rows of the weight (embedding lookup) as dense values.
    public func rows(_ ids: MLXArray, dtype: DType = .bfloat16) -> MLXArray {
        switch self {
        case .dense(let w): return w.take(ids, axis: 0).asType(dtype)
        case .quantized(let p, let s, let b, let g, let bits, _):
            return dequantized(p.take(ids, axis: 0), scales: s.take(ids, axis: 0), biases: b.take(ids, axis: 0),
                               groupSize: g, bits: bits).asType(dtype)
        case .rotated(let base, let h):
            return Self.rotate(base.rows(ids, dtype: .float32), h.T).asType(dtype)
        case .rowInt8(let base, _):
            return base.rows(ids, dtype: dtype)
        case .lora(let base, _):
            return base.rows(ids, dtype: dtype)
        }
    }

    /// ComfyUI "comfy_quant" INT8 (int8_tensorwise: per-row or per-tensor scale, optional ConvRot) as an MLX
    /// 8-bit affine weight. Exact: value = scale·q = scale·(u − 128).
    public static func comfyInt8(_ q: MLXArray, scale: MLXArray, descriptor: String, int8GPU: Bool = false) -> StoredWeight {
        let n = q.dim(0), k = q.dim(-1)
        let row = broadcast(scale.asType(.float32).reshaped(-1, 1), to: [n, 1])
        // MLX quantizes groups of 32 or 64 inputs; tiny layers (Krea 2's text projector [1, 12]) stay dense
        guard k % 32 == 0 else { return .dense((q.asType(.float32) * row).asType(.bfloat16)) }
        let u = (q.asType(.int16) + 128).asType(.uint8)
        return comfyPacked(u.view(dtype: .uint32), shape: [n, k], scale: scale, descriptor: descriptor, int8GPU: Int8GPU.enabled || int8GPU)
    }

    /// The same from weight bytes already stored as int8 + 128 (four per uint32). `hadamard`: a shared 256 matrix.
    static func comfyPacked(_ packed: MLXArray, shape: [Int], scale: MLXArray, descriptor: String, int8GPU: Bool,
                            hadamard: MLXArray? = nil) -> StoredWeight {
        let n = shape[0], k = shape[1], g = k % 64 == 0 ? 64 : 32
        let row = broadcast(scale.asType(.float32).reshaped(-1, 1), to: [n, 1])
        // BF16 scales: MLX's quantized matmul is much slower with FP32 scales (rows lose < 0.2 % scale precision)
        let st: DType = ProcessInfo.processInfo.environment["INT8_F32_SCALES"] == "1" ? .float32 : .bfloat16
        let scales = repeated(row, count: k / g, axis: 1).asType(st)
        var base = StoredWeight.quantized(packed: packed, scales: scales, biases: scales * -128,
                                          groupSize: g, bits: 8, shape: [n, k])
        if int8GPU { base = .rowInt8(base, rowScale: row.reshaped(-1)) }
        if descriptor.replacingOccurrences(of: " ", with: "").contains("\"convrot\":true") {
            var size = 256
            if let r = descriptor.range(of: #"convrot_groupsize"\s*:\s*(\d+)"#, options: .regularExpression) {
                size = Int(descriptor[r].split(separator: ":").last!.trimmingCharacters(in: .whitespaces)) ?? 256
            }
            if let hadamard, hadamard.dim(0) == size { return .rotated(base, hadamard: hadamard) }
            return .rotated(base, hadamard: hadamardMatrix(size))
        }
        return base
    }
}

public struct GGUFFile {
    public let url: URL
    public let metadata: [String: Any]
    public let tensors: [String: (type: GGMLType, shape: [Int], offset: Int)]
    let data: Data
    let dataStart: Int

    public var architecture: String? { metadata["general.architecture"] as? String }

    public static func isGGUF(_ url: URL) -> Bool {
        guard let h = try? FileHandle(forReadingFrom: url) else { return false }
        defer { try? h.close() }
        return (try? h.read(upToCount: 4)) == Data("GGUF".utf8)
    }

    public init(url: URL) throws {
        self.url = url
        let data = try Data(contentsOf: url, options: .alwaysMapped)
        var pos = 0
        func read<T: FixedWidthInteger>(_: T.Type) throws -> T {
            guard pos + MemoryLayout<T>.size <= data.count else { throw SDXLError.unsupported("GGUF: file too short") }
            let v = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: pos, as: T.self) }
            pos += MemoryLayout<T>.size
            return T(littleEndian: v)
        }
        func readInt() throws -> Int {
            guard let v = Int(exactly: try read(UInt64.self)) else {
                throw SDXLError.unsupported("GGUF: integer overflow")
            }
            return v
        }
        func readString() throws -> String {
            let n = try readInt()
            guard n >= 0, n <= data.count - pos else { throw SDXLError.unsupported("GGUF: kaputter Text") }
            let s = String(decoding: data[data.startIndex + pos ..< data.startIndex + pos + n], as: UTF8.self)
            pos += n
            return s
        }
        func readValue(_ type: UInt32) throws -> Any {
            switch type {
            case 0: return Int(try read(UInt8.self))
            case 1: return Int(try read(Int8.self))
            case 2: return Int(try read(UInt16.self))
            case 3: return Int(try read(Int16.self))
            case 4: return Int(try read(UInt32.self))
            case 5: return Int(try read(Int32.self))
            case 6: return Float(bitPattern: try read(UInt32.self))
            case 7: return try read(UInt8.self) != 0
            case 8: return try readString()
            case 9:
                let t = try read(UInt32.self), n = try readInt()
                var arr: [Any] = []
                arr.reserveCapacity(min(n, 1 << 20))
                for _ in 0 ..< n { arr.append(try readValue(t)) }
                return arr
            case 10: return try readInt()
            case 11: return Int(try read(Int64.self))
            case 12: return Double(bitPattern: try read(UInt64.self))
            default: throw SDXLError.unsupported("GGUF: unknown metadata type \(type)")
            }
        }
        guard try read(UInt32.self) == 0x4655_4747 else { throw SDXLError.unsupported("Invalid GGUF file: \(url.lastPathComponent)") }
        let version = try read(UInt32.self)
        guard version >= 2 else { throw SDXLError.unsupported("Unsupported GGUF version \(version)") }
        let tensorCount = try readInt(), kvCount = try readInt()
        var meta: [String: Any] = [:]
        for _ in 0 ..< kvCount {
            let key = try readString()
            meta[key] = try readValue(try read(UInt32.self))
        }
        var infos: [String: (GGMLType, [Int], Int)] = [:]
        for _ in 0 ..< tensorCount {
            let name = try readString()
            let nd = Int(try read(UInt32.self))
            var ne: [Int] = []
            for _ in 0 ..< nd { ne.append(try readInt()) }
            let raw = try read(UInt32.self)
            let offset = try readInt()
            guard let t = GGMLType(rawValue: raw) else {
                throw SDXLError.unsupported("GGUF: unsupported tensor format \(raw) for \(name)")
            }
            infos[name] = (t, Array(ne.reversed()), offset)  // GGUF lists the innermost dimension first
        }
        let align = (meta["general.alignment"] as? Int) ?? 32
        guard align > 0 else { throw SDXLError.unsupported("GGUF: invalid alignment") }
        self.data = data
        dataStart = (pos + align - 1) / align * align
        metadata = meta
        tensors = infos.mapValues { (type: $0.0, shape: $0.1, offset: $0.2) }
    }

    public static func blockInfo(_ t: GGMLType) -> (elements: Int, bytes: Int)? {
        switch t {
        case .f32: return (1, 4)
        case .f16, .bf16: return (1, 2)
        case .q8_0: return (32, 34)
        case .iq4_nl, .q4_0: return (32, 18)
        case .q4_1: return (32, 20)
        case .q5_0: return (32, 22)
        case .q5_1: return (32, 24)
        case .q4_K: return (256, 144)
        case .q5_K: return (256, 176)
        case .q6_K: return (256, 210)
        case .q2_K: return (256, 84)
        case .q3_K: return (256, 110)
        default: return nil
        }
    }

    func bytes(_ name: String) throws -> (Data, GGMLType, [Int]) {
        guard let info = tensors[name] else { throw SDXLError.missingFile("GGUF tensor \(name)") }
        guard let (el, by) = Self.blockInfo(info.type) else {
            throw SDXLError.unsupported("GGUF: unsupported format \(info.type) for \(name)")
        }
        var count = 1
        for d in info.shape {
            guard d >= 0 else { throw SDXLError.unsupported("GGUF: invalid tensor shape for \(name)") }
            let (next, overflow) = count.multipliedReportingOverflow(by: d)
            guard !overflow else { throw SDXLError.unsupported("GGUF: tensor size overflow for \(name)") }
            count = next
        }
        guard count % el == 0 else { throw SDXLError.unsupported("GGUF: misaligned tensor size for \(name)") }
        let (size, sizeOverflow) = (count / el).multipliedReportingOverflow(by: by)
        guard !sizeOverflow, info.offset >= 0, dataStart <= data.count, info.offset <= data.count - dataStart,
              size <= data.count - dataStart - info.offset else {
            throw SDXLError.unsupported("GGUF: tensor out of bounds for \(name)")
        }
        let start = data.startIndex + dataStart + info.offset
        return (data[start ..< start + size], info.type, info.shape)
    }

    static let iq4nlValues: [Int16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

    /// Loads one tensor. 2-D Q8_0/IQ4_NL weights stay quantized (exact 8-bit affine, group 32).
    public func weight(_ name: String, keepQuantized: Bool = true) throws -> StoredWeight {
        let (raw, type, shape) = try bytes(name)
        switch type {
        case .f32: return .dense(MLXArray(raw, shape, type: Float.self))
        case .f16: return .dense(MLXArray(raw, shape, type: Float16.self))
        case .bf16: return .dense(MLXArray(raw, shape, dtype: .bfloat16))
        case .q8_0, .iq4_nl:
            let blocks = raw.count / 34 * (type == .q8_0 ? 1 : 0) + raw.count / 18 * (type == .iq4_nl ? 1 : 0)
            let bytesPerBlock = type == .q8_0 ? 34 : 18
            let b = MLXArray(raw, [blocks, bytesPerBlock], type: UInt8.self)
            let d = b[0..., 0 ..< 2].view(dtype: .float16).asType(.float32).reshaped(blocks)  // block scale
            var u: MLXArray  // codes as uint8 = signed value + 128
            if type == .q8_0 {
                u = (b[0..., 2...].view(dtype: .int8).asType(.int16) + 128).asType(.uint8)
            } else {
                let qs = b[0..., 2...]
                let lo = qs & UInt8(0x0F), hi = qs >> UInt8(4)
                let table = MLXArray(Self.iq4nlValues) + 128
                u = table.take(concatenated([lo, hi], axis: 1).asType(.int32), axis: 0).asType(.uint8)
            }
            guard let cols = shape.last else { throw SDXLError.unsupported("GGUF: invalid quantized shape") }
            let rows = shape.dropLast().reduce(1, *)
            if keepQuantized && shape.count == 2 && cols % 32 == 0 {
                let packed = u.reshaped(rows, cols).view(dtype: .uint32)
                let scales = d.reshaped(rows, cols / 32)
                let q = StoredWeight.quantized(packed: packed, scales: scales.asType(.float16), biases: (scales * -128).asType(.float16),
                                               groupSize: 32, bits: 8, shape: shape)
                return q
            }
            let values = (u.asType(.float32) - 128) * d.reshaped(blocks, 1)
            return .dense(values.reshaped(shape).asType(.bfloat16))
        case .q4_0, .q4_1, .q4_K, .q5_0, .q5_1, .q5_K, .q6_K, .q2_K, .q3_K:
            return Self.decodeBlocks(raw, type: type, shape: shape, keepQuantized: keepQuantized)
        default:
            throw SDXLError.unsupported("GGUF: unsupported format \(type) for \(name).")
        }
    }

    /// Q4_0 / Q4_1 / Q4_K -> exact MLX 4-bit (group 32); Q5_x / Q6_K / Q3_K / Q2_K -> MLX 8-bit (group 32).
    public static func decodeBlocks(_ raw: Data, type: GGMLType, shape: [Int], keepQuantized: Bool = true) -> StoredWeight {
        let (per, _) = blockInfo(type)!
        let count = shape.reduce(1, *), blocks = count / per
        return raw.withUnsafeBytes { p -> StoredWeight in
            if keepQuantized, shape.count == 2, [.q4_0, .q4_1, .q4_K].contains(type) {
                var codes = [UInt8](repeating: 0, count: count)
                var scales = [Float](repeating: 0, count: count / 32), biases = scales
                GGUFDecode.affine4(type, p, blocks: blocks, codes: &codes, scales: &scales, biases: &biases)
                let n = shape[0], k = shape[1]
                let shifts = MLXArray((0 ..< 8).map { UInt32(1) << UInt32(4 * $0) })
                let packed = (MLXArray(codes, [n, k / 8, 8]).asType(.uint32) * shifts).sum(axis: -1).asType(.uint32)
                // FP16 scales/offsets: BF16 offsets lose too much precision for affine codes
                return .quantized(packed: packed, scales: MLXArray(scales, [n, k / 32]).asType(.float16), biases: MLXArray(biases, [n, k / 32]).asType(.float16),
                                  groupSize: 32, bits: 4, shape: shape)
            }
            if keepQuantized, shape.count == 2, shape[1] % 32 == 0 {
                // Q5_x / Q6_K / Q3_K / Q2_K: MLX 8-bit affine codes per 32 values (half of BF16; the 8-bit grid is far finer
                // than the 2–6-bit source grid), converted in row blocks so no full FP32 copy exists at once
                let n = shape[0], k = shape[1], rowsPerChunk = max(1, (1 << 22) / k)
                let bytesPerRow = k / per * blockInfo(type)!.1
                var packedParts: [MLXArray] = [], scaleParts: [MLXArray] = [], biasParts: [MLXArray] = []
                var r = 0
                while r < n {
                    let rows = min(rowsPerChunk, n - r)
                    let sub = UnsafeRawBufferPointer(rebasing: p[(r * bytesPerRow) ..< ((r + rows) * bytesPerRow)])
                    let values = MLXArray(GGUFDecode.decode(type, sub, blocks: rows * k / per), [rows, k])
                    let (wq, sc, bi) = quantized(values, groupSize: 32, bits: 8)
                    let s16 = sc.asType(.float16), b16 = bi!.asType(.float16)
                    eval(wq, s16, b16)
                    packedParts.append(wq); scaleParts.append(s16); biasParts.append(b16)
                    r += rows
                }
                return .quantized(packed: concatenated(packedParts, axis: 0), scales: concatenated(scaleParts, axis: 0),
                                  biases: concatenated(biasParts, axis: 0), groupSize: 32, bits: 8, shape: shape)
            }
            let values = GGUFDecode.decode(type, p, blocks: blocks)
            return .dense(MLXArray(values, shape).asType(.bfloat16))
        }
    }
}
