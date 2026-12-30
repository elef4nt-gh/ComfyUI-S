// Reads a safetensors file block by block, for models that are larger than the memory they may use: the caller asks for
// one block's weights, the next block is read by a background thread meanwhile, and a block's memory is free again as
// soon as the GPU is done with it. The order "one block running, one queued, one being read" follows h3-image-mlx
// (https://github.com/Anionex/h3-image-mlx, Apache-2.0).
//
// Large tensors are read into page-aligned memory that Metal uses without a copy. Nothing here runs on the GPU.

import Foundation
import MLX

/// Page-aligned memory blocks of a stream, reused between blocks (all blocks of a model have the same sizes).
final class PageStore: @unchecked Sendable {
    private let lock = NSLock()
    private var spare: [Int: [UnsafeMutableRawPointer]] = [:]
    private var open = true

    final class Buffer: @unchecked Sendable {
        let pointer: UnsafeMutableRawPointer, size: Int
        private let store: PageStore
        fileprivate init(pointer: UnsafeMutableRawPointer, size: Int, store: PageStore) {
            self.pointer = pointer; self.size = size; self.store = store
        }
        deinit { store.give(pointer, size) }
    }

    func take(_ bytes: Int) throws -> Buffer {
        let page = 16384
        let size = max(page, (bytes + page - 1) / page * page)
        lock.lock()
        open = true
        let reused = spare[size]?.popLast()
        lock.unlock()
        if let reused { return Buffer(pointer: reused, size: size, store: self) }
        var p: UnsafeMutableRawPointer?
        guard posix_memalign(&p, page, size) == 0, let p else { throw SDXLError.unsupported("Insufficient memory for one model block.") }
        return Buffer(pointer: p, size: size, store: self)
    }

    private func give(_ p: UnsafeMutableRawPointer, _ size: Int) {
        lock.lock()
        defer { lock.unlock() }
        if open { spare[size, default: []].append(p) } else { free(p) }
    }

    /// Frees the spare memory; blocks still in use are freed when the GPU returns them.
    func close() {
        lock.lock()
        defer { lock.unlock() }
        open = false
        for p in spare.values.joined() { free(p) }
        spare = [:]
    }

    deinit { for p in spare.values.joined() { free(p) } }
}

public final class BlockStream {
    struct Entry { let dtype: String, shape: [Int], offset: Int, length: Int }

    public let url: URL
    public let metadata: [String: String]
    let entries: [String: Entry]
    /// Quantization descriptors that are only in the file's metadata, by layer name.
    private let descriptors: [String: String]
    public let fileBytes: Int
    private let fd: Int32
    private let store = PageStore()
    private let queue = DispatchQueue(label: "comfyswift.blockstream", qos: .userInitiated)
    private var pending: (prefix: String, job: Job)?
    private var kept: [String: [String: StoredWeight]] = [:]
    private lazy var hadamard = hadamardMatrix(256)
    /// Keeps every block after its first use (needs memory for the whole model).
    public var resident = false { didSet { if !resident { kept = [:] } } }
    /// Int8 weights run on the GPU's neural accelerators (M5 and later) instead of MLX's 8-bit path.
    var int8GPU = Int8GPU.enabled
    /// Seconds spent waiting for the disk and bytes read since the last `resetStatistics`.
    public private(set) var waited = 0.0, bytesRead = 0

    private enum Raw { case pages(PageStore.Buffer), bytes(Data) }
    private final class Job: @unchecked Sendable {
        let done = DispatchGroup()
        var result: Result<[String: Raw], Error> = .success([:])
    }

    public init(url: URL) throws {
        self.url = url
        let f = open(url.path, O_RDONLY)
        guard f >= 0 else { throw SDXLError.missingFile(url.path) }
        var parsed: (entries: [String: Entry], metadata: [String: String], size: Int)?
        do {
            var size = stat()
            var n: UInt64 = 0
            guard fstat(f, &size) == 0, pread(f, &n, 8, 0) == 8, n > 1, n < 200_000_000, Int(n) + 8 <= Int(size.st_size) else {
                throw SDXLError.unsupported("Corrupt safetensors file: \(url.lastPathComponent)")
            }
            let length = Int(UInt64(littleEndian: n))
            var head = Data(count: length)
            let got = head.withUnsafeMutableBytes { pread(f, $0.baseAddress!, length, 8) }
            guard got == length, let obj = try JSONSerialization.jsonObject(with: head) as? [String: Any] else {
                throw SDXLError.unsupported("Corrupt safetensors file: \(url.lastPathComponent)")
            }
            let payload = Int(size.st_size) - 8 - length
            var all: [String: Entry] = [:]
            for (k, v) in obj {
                guard let d = v as? [String: Any], let t = d["dtype"] as? String, let s = d["shape"] as? [Int],
                      let o = d["data_offsets"] as? [Int], o.count == 2 else { continue }
                guard o[0] >= 0, o[1] >= o[0], o[1] <= payload else {
                    throw SDXLError.unsupported("Incomplete file: \(url.lastPathComponent)")
                }
                let entryLength = o[1] - o[0]
                if let width = Self.dtypeWidth(t) {
                    var expected = width
                    for dim in s {
                        guard dim >= 0 else {
                            throw SDXLError.unsupported("Invalid tensor size in \(url.lastPathComponent): \(k)")
                        }
                        let (next, overflow) = expected.multipliedReportingOverflow(by: dim)
                        guard !overflow, next <= entryLength else {
                            throw SDXLError.unsupported("Invalid tensor size in \(url.lastPathComponent): \(k)")
                        }
                        expected = next
                    }
                    guard expected == entryLength else {
                        throw SDXLError.unsupported("Invalid tensor size in \(url.lastPathComponent): \(k)")
                    }
                }
                all[k] = Entry(dtype: t, shape: s, offset: 8 + length + o[0], length: entryLength)
            }
            parsed = (all, obj["__metadata__"] as? [String: String] ?? [:], Int(size.st_size))
        } catch {
            close(f)
            throw error
        }
        fd = f
        entries = parsed!.entries
        metadata = parsed!.metadata
        descriptors = layerDescriptors(metadata: parsed!.metadata)
        fileBytes = parsed!.size
    }

    deinit {
        pending?.job.done.wait()
        close(fd)
    }

    public func has(_ name: String) -> Bool { entries[name] != nil }
    public func shape(_ name: String) -> [Int]? { entries[name]?.shape }
    public func resetStatistics() { waited = 0; bytesRead = 0 }

    /// Number of consecutive blocks named "<prefix>0.", "<prefix>1.", …
    public func count(_ prefix: String, probe: String) -> Int {
        var n = 0
        while entries["\(prefix)\(n).\(probe)"] != nil { n += 1 }
        return n
    }

    /// Read a small identification sample without materializing the tensor in MLX.
    func tensorPrefix(_ name: String, bytes: Int) -> Data? {
        guard let entry = entries[name], bytes > 0, bytes <= entry.length else { return nil }
        var data = Data(count: bytes)
        let count = data.withUnsafeMutableBytes { pread(fd, $0.baseAddress!, bytes, off_t(entry.offset)) }
        return count == bytes ? data : nil
    }

    // MARK: Single tensors

    static func dtypeWidth(_ name: String) -> Int? {
        switch name {
        case "F32", "I32": return 4
        case "F16", "BF16": return 2
        case "I8", "U8": return 1
        case "I64": return 8
        default: return nil
        }
    }

    static func dtype(_ name: String) throws -> DType {
        switch name {
        case "F32": return .float32
        case "F16": return .float16
        case "BF16": return .bfloat16
        case "I8": return .int8
        case "U8": return .uint8
        case "I32": return .int32
        case "I64": return .int64
        default: throw SDXLError.unsupported("Unsupported safetensors type \(name).")
        }
    }

    private static func read(_ fd: Int32, _ p: UnsafeMutableRawPointer, _ length: Int, _ offset: Int) -> Bool {
        var done = 0
        while done < length {
            let n = pread(fd, p + done, length - done, off_t(offset + done))
            if n < 0 && errno == EINTR { continue }
            if n <= 0 { return false }
            done += n
        }
        return true
    }

    private func bytes(_ name: String, offset: Int = 0, length: Int? = nil) throws -> Data {
        guard let e = entries[name] else { throw SDXLError.unsupported("Missing weight in \(url.lastPathComponent): \(name)") }
        let n = length ?? e.length
        var d = Data(count: n)
        let ok = n == 0 || d.withUnsafeMutableBytes { Self.read(fd, $0.baseAddress!, n, e.offset + offset) }
        guard ok else { throw SDXLError.unsupported("Read error: \(url.lastPathComponent) (\(name))") }
        return d
    }

    /// Small ComfyUI descriptors are JSON stored as byte tensors next to the weights.
    func quantizationDescriptor(_ name: String) -> [String: Any]? {
        let key = name + ".comfy_quant"
        guard let entry = entries[key], entry.dtype == "U8", (1 ... 4096).contains(entry.length),
              entry.shape == [entry.length], let data = try? bytes(key) else { return nil }
        return try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    }

    /// One tensor as stored (copied into MLX memory; for small tensors).
    public func tensor(_ name: String) throws -> MLXArray {
        let d = try bytes(name), e = entries[name]!
        return MLXArray(d, e.shape, dtype: try Self.dtype(e.dtype))
    }

    /// Rows of a dense table (embedding lookup) without reading the table.
    public func rows(_ name: String, _ ids: [Int32]) throws -> MLXArray {
        guard let e = entries[name], e.shape.count == 2, e.shape[0] > 0 else { throw SDXLError.unsupported("Missing weight in \(url.lastPathComponent): \(name)") }
        let stride = e.length / e.shape[0]
        var all = Data(capacity: stride * ids.count)
        for id in ids {
            guard id >= 0, Int(id) < e.shape[0] else { throw SDXLError.unsupported("Token \(id) is outside table \(name).") }
            all.append(try bytes(name, offset: Int(id) * stride, length: stride))
        }
        return MLXArray(all, [ids.count, e.shape[1]], dtype: try Self.dtype(e.dtype))
    }

    // MARK: Blocks

    private func names(_ prefix: String, skip: String?) -> [String] {
        entries.keys.filter { $0.hasPrefix(prefix) && (skip == nil || !$0.contains(skip!)) && !$0.hasSuffix(".comfy_attention.config") }
    }

    /// Reads tensors into memory on the calling thread, large ones in parallel pieces.
    private static func load(_ items: [(name: String, entry: Entry)], fd: Int32, store: PageStore, file: String, ordered: Bool = false) throws -> [String: Raw] {
        var out: [String: Raw] = [:]
        for (name, e) in items {
            try RunCancellation.check()
            if e.length < 1 << 18 {
                var d = Data(count: e.length)
                let ok = e.length == 0 || d.withUnsafeMutableBytes { read(fd, $0.baseAddress!, e.length, e.offset) }
                guard ok else { throw SDXLError.unsupported("Read error: \(file) (\(name))") }
                out[name] = .bytes(d)
                continue
            }
            let buffer = try store.take(e.length)
            if ordered {
                guard read(fd, buffer.pointer, e.length, e.offset) else { throw SDXLError.unsupported("Read error: \(file) (\(name))") }
                if e.dtype == "I8" { flipSign(buffer.pointer, e.length) }
                out[name] = .pages(buffer)
                continue
            }
            let piece = 8 << 20, pieces = (e.length + piece - 1) / piece
            let flags = UnsafeMutablePointer<Bool>.allocate(capacity: pieces)
            defer { flags.deallocate() }
            let signed = e.dtype == "I8", base = buffer.pointer
            DispatchQueue.concurrentPerform(iterations: pieces) { i in
                let at = i * piece, n = min(piece, e.length - at)
                flags[i] = read(fd, base + at, n, e.offset + at)
                if signed { flipSign(base + at, n) }
            }
            guard (0 ..< pieces).allSatisfy({ flags[$0] }) else { throw SDXLError.unsupported("Read error: \(file) (\(name))") }
            out[name] = .pages(buffer)
        }
        return out
    }

    /// int8 -> the unsigned form MLX stores (value + 128), in place.
    static func flipSign(_ p: UnsafeMutableRawPointer, _ n: Int) {
        let bytes = p.assumingMemoryBound(to: UInt8.self)
        var i = 0
        if Int(bitPattern: p) % MemoryLayout<UInt64>.alignment == 0 {
            let words = p.assumingMemoryBound(to: UInt64.self)
            let wordCount = n / 8
            for w in 0 ..< wordCount { words[w] ^= 0x8080_8080_8080_8080 }
            i = wordCount * 8
        }
        while i < n {
            bytes[i] ^= 0x80
            i += 1
        }
    }

    private func start(_ prefix: String, skip: String?) -> Job {
        let job = Job()
        let items = names(prefix, skip: skip).map { (name: $0, entry: entries[$0]!) }
        job.done.enter()
        queue.async { [fd, store, url] in
            job.result = Result { try Self.load(items, fd: fd, store: store, file: url.lastPathComponent) }
            job.done.leave()
        }
        return job
    }

    /// Starts reading a block that is needed soon.
    public func prefetch(_ prefix: String, skip: String? = nil) {
        guard kept[prefix] == nil, pending?.prefix != prefix else { return }
        pending = (prefix, start(prefix, skip: skip))
    }

    /// The weights of one block, names without the prefix. `keep: false`: never kept in memory.
    public func block(_ prefix: String, skip: String? = nil, keep: Bool = true) throws -> [String: StoredWeight] {
        try RunCancellation.check()
        if let b = kept[prefix] { return b }
        let t0 = Date()
        let job = pending?.prefix == prefix ? pending!.job : start(prefix, skip: skip)
        if pending?.prefix == prefix { pending = nil }
        job.done.wait()
        waited += Date().timeIntervalSince(t0)
        let raw = try job.result.get()
        job.result = .success([:])
        guard !raw.isEmpty else { throw SDXLError.unsupported("Missing block in \(url.lastPathComponent): \(prefix)") }
        let out = try unpack(raw, stripping: prefix)
        if resident && keep { kept[prefix] = out }
        return out
    }

    /// Resident models can read whole tensors in disk order. Keep the parallel
    /// chunks and prefetch queue for models streamed one block at a time.
    func orderedWeights(_ names: [String], stripping prefix: String) throws -> [String: StoredWeight] {
        let items = names.map { (name: $0, entry: entries[$0]!) }.sorted { $0.entry.offset < $1.entry.offset }
        let raw = try Self.load(items, fd: fd, store: store, file: url.lastPathComponent, ordered: true)
        return try unpack(raw, stripping: prefix)
    }

    /// The image transformers below share the same ComfyUI namespaces.
    /// Keep each model's FP8 policy when its checkpoint needs the general reader.
    static func transformerWeights(_ url: URL, quantizeFP8: Bool = false) throws -> [String: StoredWeight] {
        let prefixes = ["model.diffusion_model.", "diffusion_model."]
        return try directWeights(url, prefixes: prefixes)
            ?? loadStoredWeights(url, stripPrefixes: prefixes, quantizeFP8: quantizeFP8)
    }

    /// Only bypass the general loader for plain floating-point connectors or
    /// ConvRot projections with a row scale. Mixed FP8, GGUF, MLX affine and
    /// unusual scale layouts still require the conversions in loadStoredWeights.
    static func directWeights(_ url: URL, prefixes: [String], denseOnly: Bool = false,
                              include: (String) -> Bool = { _ in true }) throws -> [String: StoredWeight]? {
        guard url.pathExtension.lowercased() == "safetensors",
              ProcessInfo.processInfo.environment["SEQ_READ"] != "0" else { return nil }
        let stream = try BlockStream(url: url)
        defer { stream.finish() }
        let names = stream.entries.keys.filter { include($0) && !$0.hasSuffix(".comfy_attention.config") }
        guard !names.isEmpty else { return nil }
        // Connector projections may be outside the diffusion_model namespace.
        let prefix = prefixes.first { p in names.allSatisfy { $0.hasPrefix(p) || (denseOnly && $0.hasPrefix("text_embedding_projection.")) } } ?? ""
        guard !prefix.isEmpty || !names.contains(where: { key in prefixes.contains { key.hasPrefix($0) } }) else { return nil }
        var hasInt8 = false
        for name in names {
            let e = stream.entries[name]!
            let width: Int
            switch e.dtype {
            case "F32": width = 4
            case "F16", "BF16": width = 2
            case "U8" where !denseOnly && name.hasSuffix(".comfy_quant") && e.length <= 4096: width = 1
            case "I8" where !denseOnly:
                guard name.hasSuffix(".weight"), e.shape.count == 2, e.shape[1] % 256 == 0 else { return nil }
                let stem = String(name.dropLast(7))
                guard let scale = stream.entries[stem + ".weight_scale"], scale.dtype == "F32",
                      scale.shape == [e.shape[0], 1] || scale.shape == [e.shape[0]] else { return nil }
                let descriptor: [String: Any]?
                if stream.has(stem + ".comfy_quant") {
                    descriptor = stream.quantizationDescriptor(stem)
                } else if let text = stream.descriptors[stem] {
                    descriptor = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any]
                } else { return nil }
                guard descriptor?["format"] as? String == "int8_tensorwise", descriptor?["convrot"] as? Bool == true,
                      descriptor?["convrot_groupsize"] as? Int == 256 else { return nil }
                width = 1
                hasInt8 = true
            default: return nil
            }
            var length = width
            for dimension in e.shape {
                guard dimension > 0, dimension <= e.length / length else {
                    throw SDXLError.unsupported("Invalid tensor size in \(url.lastPathComponent): \(name)")
                }
                length *= dimension
            }
            guard length == e.length else { throw SDXLError.unsupported("Invalid tensor size in \(url.lastPathComponent): \(name)") }
        }
        guard denseOnly || hasInt8 else { return nil }
        return try stream.orderedWeights(names, stripping: prefix)
    }

    private func unpack(_ raw: [String: Raw], stripping prefix: String) throws -> [String: StoredWeight] {
        var out: [String: StoredWeight] = [:]
        for (name, value) in raw {
            try RunCancellation.check()
            let e = entries[name]!
            bytesRead += e.length
            if name.hasSuffix(".weight_scale") || name.hasSuffix(".comfy_quant") { continue }
            let key = name.hasPrefix(prefix) ? String(name.dropFirst(prefix.count)) : name
            let stem = name.hasSuffix(".weight") ? String(name.dropLast(7)) : name
            if e.dtype == "I8", let scaleRaw = raw[stem + ".weight_scale"], e.shape.count == 2 {
                var descriptor = descriptors[stem] ?? ""
                if case .bytes(let d)? = raw[stem + ".comfy_quant"] { descriptor = String(decoding: d, as: UTF8.self) }
                guard descriptor.contains("int8_tensorwise"), e.shape[1] % 32 == 0 else {
                    throw SDXLError.unsupported("Unsupported quantization format in \(url.lastPathComponent): \(descriptor)")
                }
                let packed = array(value, shape: [e.shape[0], e.shape[1] / 4], dtype: .uint32, signed: true)
                let scaleEntry = entries[stem + ".weight_scale"]!
                let scale = array(scaleRaw, shape: scaleEntry.shape, dtype: try Self.dtype(scaleEntry.dtype))
                out[key] = StoredWeight.comfyPacked(packed, shape: e.shape, scale: scale, descriptor: descriptor, int8GPU: int8GPU, hadamard: hadamard)
            } else {
                out[key] = .dense(array(value, shape: e.shape, dtype: try Self.dtype(e.dtype), restore: e.dtype == "I8"))
            }
        }
        return out
    }

    private func array(_ raw: Raw, shape: [Int], dtype: DType, signed: Bool = false, restore: Bool = false) -> MLXArray {
        switch raw {
        case .bytes(var d):
            // small int8 tensors were read unchanged: bring them into the unsigned form the caller asked for
            if signed { d.withUnsafeMutableBytes { if let p = $0.baseAddress { Self.flipSign(p, $0.count) } } }
            return MLXArray(d, shape, dtype: dtype)
        case .pages(let b):
            if restore { Self.flipSign(b.pointer, shape.reduce(1, *)) }
            return MLXArray(rawPointer: b.pointer, shape, dtype: dtype) { _ = b }
        }
    }

    /// Ends a run: drops the block read ahead and the spare memory (kept blocks stay while `resident`).
    public func finish() {
        if let p = pending { p.job.done.wait(); p.job.result = .success([:]) }
        pending = nil
        store.close()
    }
}
