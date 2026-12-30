// LTX-2 text path: Gemma tokenizer (SentencePiece BPE from tokenizer.json), Gemma 3 language model (all 49 hidden
// states, with positions aligned to a 1024-token context), per-token RMS feature extractor and the video/audio embedding connectors.
// Follows ltx_core_mlx/text_encoders/gemma/* and mlx_lm gemma3_text.

import Foundation
import MLX

public final class GemmaTokenizer {
    var vocab: [String: Int32] = [:]
    var ranks: [String: Int] = [:]  // "a b" -> rank
    var special: [(String, Int32)] = []
    var reverse: [Int32: String] = [:]
    public let bos: Int32, pad: Int32

    public init(url: URL) throws {
        let d = try Data(contentsOf: url)
        guard let j = try JSONSerialization.jsonObject(with: d) as? [String: Any], let model = j["model"] as? [String: Any],
              let v = model["vocab"] as? [String: Int], let merges = model["merges"] as? [Any] else {
            throw SDXLError.unsupported("Cannot read Gemma tokenizer: \(url.lastPathComponent)")
        }
        for (k, i) in v { vocab[k] = Int32(i) }
        for (r, m) in merges.enumerated() {
            if let pair = m as? [String], pair.count == 2 { ranks[pair[0] + " " + pair[1]] = r }
            else if let s = m as? String { ranks[s] = r }
        }
        for t in (j["added_tokens"] as? [[String: Any]]) ?? [] {
            if let c = t["content"] as? String, let id = t["id"] as? Int, (t["special"] as? Bool) == true, c.count > 1 { special.append((c, Int32(id))) }
        }
        special.sort { $0.0.count > $1.0.count }
        bos = vocab["<bos>"] ?? 2
        pad = vocab["<pad>"] ?? 0
    }

    func bpe(_ text: String) -> [Int32] {
        var syms = text.map { String($0) }
        if syms.isEmpty { return [] }
        while syms.count > 1 {
            var best = Int.max, at = -1
            for i in 0 ..< syms.count - 1 {
                if let r = ranks[syms[i] + " " + syms[i + 1]], r < best { best = r; at = i }
            }
            if at < 0 { break }
            syms[at] += syms[at + 1]
            syms.remove(at: at + 1)
        }
        var out: [Int32] = []
        for s in syms {
            if let id = vocab[s] { out.append(id); continue }
            for b in s.utf8 { out.append(vocab[String(format: "<0x%02X>", b)] ?? 3) }  // byte fallback
        }
        return out
    }

    /// <bos> + tokens; special tokens in the text are kept as single tokens.
    public func encode(_ text: String, addBOS: Bool = true) -> [Int32] {
        var out: [Int32] = addBOS ? [bos] : []
        var rest = Substring(text)
        while !rest.isEmpty {
            var nextSpecial: (Range<Substring.Index>, Int32)?
            for (s, id) in special {
                if let r = rest.range(of: s), nextSpecial == nil || r.lowerBound < nextSpecial!.0.lowerBound { nextSpecial = (r, id) }
            }
            let chunk = nextSpecial.map { rest[..<$0.0.lowerBound] } ?? rest
            if !chunk.isEmpty { out += bpe(chunk.replacingOccurrences(of: " ", with: "▁")) }
            guard let (r, id) = nextSpecial else { break }
            out.append(id)
            rest = rest[r.upperBound...]
        }
        return out
    }
}

/// Retain just the parsed vocabulary for the active LTX model. File identity
/// also catches a tokenizer replaced in place during a session.
struct LTXTokenizerCache {
    private struct Key: Equatable {
        let path: String
        let inode: UInt64
        let size: UInt64
        let modified: Date
    }

    private var entry: (Key, GemmaTokenizer)?

    mutating func get(_ url: URL) throws -> (tokenizer: GemmaTokenizer, changed: Bool) {
        let file = url.resolvingSymlinksInPath()
        let attributes = try FileManager.default.attributesOfItem(atPath: file.path)
        let key = Key(path: file.path, inode: (attributes[.systemFileNumber] as? NSNumber)?.uint64Value ?? 0,
                      size: (attributes[.size] as? NSNumber)?.uint64Value ?? 0,
                      modified: attributes[.modificationDate] as? Date ?? .distantPast)
        if let entry, entry.0 == key { return (entry.1, false) }
        let tokenizer = try GemmaTokenizer(url: file)
        entry = (key, tokenizer)
        return (tokenizer, true)
    }
}

/// LTX conditioning only. Keep the table of contents and the small normalization
/// vectors, then read one layer's projections in file order. A layer may span files.
struct GemmaBF16Layers {
    private static let prefix = "language_model.model."
    private typealias Group = [URL: (file: BlockStream, keys: [String])]
    private let parts: [Group]
    private let norms: Group
    let table: BlockStream
    let hidden: Int, heads: Int, kvHeads: Int
    var count: Int { parts.count }

    init?(files: [URL]) throws {
        guard ProcessInfo.processInfo.environment["SEQ_READ"] != "0" else { return nil }
        let prefix = Self.prefix, embedding = prefix + "embed_tokens.weight", layers = prefix + "layers."
        var owners = [String: BlockStream]()
        var indices = Set<Int>()
        for file in files.sorted(by: { $0.path < $1.path }) {
            try RunCancellation.check()
            let shard = try BlockStream(url: file)
            for (name, entry) in shard.entries where name.hasPrefix(prefix) {
                guard entry.dtype == "BF16", owners[name] == nil else { return nil }
                owners[name] = shard
                if name.hasPrefix(layers),
                   let i = Int(name.dropFirst(layers.count).prefix(while: { $0.isNumber })) {
                    indices.insert(i)
                }
            }
        }
        guard let table = owners[embedding], let shape = table.shape(embedding), shape.count == 2,
              !indices.isEmpty, indices == Set(0..<indices.count) else { return nil }
        func checked(_ key: String, _ expected: [Int]) throws -> BlockStream {
            guard let file = owners[key], let e = file.entries[key], e.shape == expected else {
                throw SDXLError.unsupported("Invalid Gemma 3 tensor: \(key)")
            }
            var bytes = 2
            for n in expected {
                guard n > 0, n <= e.length / bytes else { throw SDXLError.unsupported("Invalid Gemma 3 dimensions: \(key)") }
                bytes *= n
            }
            guard bytes == e.length else { throw SDXLError.unsupported("Invalid Gemma 3 size: \(key)") }
            return file
        }
        _ = try checked(embedding, shape)
        let h = shape[1], first = prefix + "layers.0."
        func rows(_ stem: String) throws -> Int {
            let key = first + stem + ".weight"
            guard let n = owners[key]?.shape(key)?.first, n > 0 else {
                throw SDXLError.unsupported("Missing Gemma 3 projection: \(key)")
            }
            return n
        }
        let q = try rows("self_attn.q_proj"), k = try rows("self_attn.k_proj"), ff = try rows("mlp.up_proj")
        guard q % 256 == 0, k % 256 == 0, q % k == 0 else {
            throw SDXLError.unsupported("Invalid Gemma 3 attention dimensions")
        }
        let matrices = ["self_attn.q_proj": [q,h], "self_attn.k_proj": [k,h], "self_attn.v_proj": [k,h],
                        "self_attn.o_proj": [h,q], "mlp.up_proj": [ff,h], "mlp.gate_proj": [ff,h], "mlp.down_proj": [h,ff]]
        let vectors = ["self_attn.q_norm": 256, "self_attn.k_norm": 256, "input_layernorm": h,
                       "post_attention_layernorm": h, "pre_feedforward_layernorm": h, "post_feedforward_layernorm": h]
        var groups = [Group](), small = Group()
        for i in 0..<indices.count {
            let p = prefix + "layers.\(i)."
            var keys = Group()
            for (stem, dims) in matrices {
                let key = p + stem + ".weight"
                let file = try checked(key, dims)
                keys[file.url, default: (file, [])].keys.append(key)
            }
            groups.append(keys)
            for (stem, dim) in vectors {
                let key = p + stem + ".weight"
                let file = try checked(key, [dim])
                small[file.url, default: (file, [])].keys.append(key)
            }
        }
        self.table = table
        hidden = h
        heads = q / 256
        kvHeads = k / 256
        parts = groups
        norms = small
    }

    private func read(_ group: Group) throws -> [String: StoredWeight] {
        var weights = [String: StoredWeight]()
        for (file, keys) in group.values {
            try RunCancellation.check()
            defer { file.finish() }
            let values = try file.orderedWeights(keys, stripping: Self.prefix)
            weights.merge(values) { current, _ in current }
        }
        return weights
    }

    func normalization() throws -> [String: StoredWeight] { try read(norms) }
    func projections(_ layer: Int) throws -> [String: StoredWeight] { try read(parts[layer]) }
}

/// Gemma 3 text model (mlx_lm gemma3_text): returns the embedding output and every layer's output.
public final class Gemma3Text {
    let w: [String: StoredWeight]
    let hidden: Int, layers: Int, heads: Int, kvHeads: Int, headDim = 256
    let eps: Float = 1e-6
    let slidingPattern = 6
    let localTheta: Float = 10000, globalTheta: Float = 1_000_000, globalScale: Float = 8
    let queryScale: Float = 256

    // Generation needs the complete tied output matrix. Only LTX conditioning
    // can fetch the rows of the input tokens from an open ConvRot package.
    private let embeddingTable: BlockStream?
    private var streamed: GemmaBF16Layers?

    init(streaming source: GemmaBF16Layers) throws {
        streamed = source
        embeddingTable = source.table
        hidden = source.hidden
        layers = source.count
        heads = source.heads
        kvHeads = source.kvHeads
        w = try source.normalization()
    }

    public convenience init(dir: URL) throws {
        try self.init(dir: dir, sparse: false)
    }

    init(dir: URL, sparse: Bool) throws {
        let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil).filter { $0.pathExtension == "safetensors" }
        let weights: [String: StoredWeight]
        if files.count == 1, let converted = try Self.convRotWeights(files[0], sparse: sparse) {
            weights = converted.weights
            embeddingTable = converted.table
        } else if sparse, let direct = try Self.bf16Weights(files) {
            weights = direct.weights
            embeddingTable = direct.table
        } else {
            embeddingTable = nil
            weights = try Self.mlxWeights(dir, files)
        }
        guard let emb = weights["embed_tokens.weight"]?.shape ?? embeddingTable?.shape("language_model.model.embed_tokens.weight"),
              emb.count == 2 else { throw SDXLError.unsupported("No Gemma 3 text model in \(dir.lastPathComponent)") }
        w = weights
        hidden = emb[1]
        var n = 0
        while weights["layers.\(n).self_attn.q_proj.weight"] != nil { n += 1 }
        layers = n
        heads = weights["layers.0.self_attn.q_proj.weight"]!.shape[0] / headDim
        kvHeads = weights["layers.0.self_attn.k_proj.weight"]!.shape[0] / headDim
    }

    /// LTX only needs the rows of the input tokens. Read dense language weights
    /// in file order, skipping the tied output head, vision tower and unused embeddings.
    /// Affine and mixed checkpoints continue through the standard MLX loader.
    private static func bf16Weights(_ files: [URL]) throws
        -> (weights: [String: StoredWeight], table: BlockStream)? {
        let prefix = "language_model.model.", table = prefix + "embed_tokens.weight"
        let shards = try files.sorted { $0.path < $1.path }.map { try BlockStream(url: $0) }
        guard let source = shards.first(where: { $0.has(table) }),
              let emb = source.entries[table], emb.dtype == "BF16", emb.shape.count == 2,
              emb.shape[0] > 0, emb.shape[1] > 0, emb.shape[1] <= emb.length / 2 / emb.shape[0],
              emb.length == emb.shape[0] * emb.shape[1] * 2 else { return nil }
        var keys = Set<String>()
        for shard in shards {
            for (name, entry) in shard.entries where name.hasPrefix(prefix) {
                guard entry.dtype == "BF16", keys.insert(name).inserted else { return nil }
            }
        }
        var result: [String: StoredWeight] = [:]
        for shard in shards {
            try RunCancellation.check()
            let selected = Set(shard.entries.keys.filter {
                $0.hasPrefix(prefix) && $0 != table
            })
            if selected.isEmpty { continue }
            guard let loaded = try BlockStream.directWeights(shard.url, prefixes: [prefix], denseOnly: true,
                                                             include: selected.contains) else { return nil }
            result.merge(loaded) { _, value in value }
        }
        return (result, source)
    }

    private static func mlxWeights(_ dir: URL, _ files: [URL]) throws -> [String: StoredWeight] {
        // sharded MLX checkpoint: weight / scales / biases can sit in different shards, so merge first
        var raw: [String: MLXArray] = [:]
        for f in files { for (k, v) in try loadArrays(url: f) { raw[k] = v } }
        var bits = 4, group = 64
        if let d = try? Data(contentsOf: dir.appending(path: "config.json")), let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
           let q = j["quantization"] as? [String: Any] { bits = q["bits"] as? Int ?? bits; group = q["group_size"] as? Int ?? group }
        var weights: [String: StoredWeight] = [:]
        for (k0, v) in raw {
            guard let r = k0.range(of: "language_model.model.") ?? k0.range(of: "model.language_model.") else { continue }
            let k = String(k0[r.upperBound...])
            guard v.dtype != .int8 else { throw SDXLError.unsupported("Missing Gemma 3 INT8 format information.") }
            if k.hasSuffix(".scales") || k.hasSuffix(".biases") { continue }
            let stem = String(k0.dropLast(7))
            if k0.hasSuffix(".weight"), v.dtype == .uint32, let sc = raw[stem + ".scales"], let bi = raw[stem + ".biases"] {
                let st: DType = sc.dtype == .float32 ? .bfloat16 : sc.dtype
                weights[k] = .quantized(packed: v, scales: sc.asType(st), biases: bi.asType(st), groupSize: group, bits: bits, shape: [v.dim(0), v.dim(1) * 32 / bits])
            } else {
                weights[k] = .dense(v)
            }
        }
        return weights
    }

    func norm(_ x: MLXArray, _ name: String) -> MLXArray {
        MLXFast.rmsNorm(x, weight: (w.vector(name, .float32) + 1).asType(x.dtype), eps: eps)
    }

    /// RoPE (split halves) for the retained suffix of the original sequence; global layers use linear scaling (positions / 8).
    func ropeTables(_ n: Int, offset: Int, theta: Float, scale: Float) -> (MLXArray, MLXArray) {
        let half = headDim / 2
        let inv = MLXArray((0 ..< half).map { 1 / pow(theta, Float(2 * $0) / Float(headDim)) })
        let f = (MLXArray(offset ..< (offset + n)).asType(.float32) / scale).reshaped(n, 1) * inv.reshaped(1, half)
        let e = concatenated([f, f], axis: -1)
        return (cos(e), sin(e))
    }

    /// ids (left padded) + valid mask -> [embedding, layer 1 ... layer L] hidden states [1, T, hidden] (BF16)
    public func allHiddenStates(_ ids: [Int32], valid: [Bool], positionOffset: Int = 0) throws -> [MLXArray] {
        let t = ids.count
        let embeddings: MLXArray
        if let table = embeddingTable {
            let unique = Set(ids).sorted()
            let indices = Dictionary(uniqueKeysWithValues: unique.enumerated().map { ($1, Int32($0)) })
            let rows = try table.rows("language_model.model.embed_tokens.weight", unique)
            embeddings = rows.take(MLXArray(ids.map { indices[$0]! }), axis: 0)
        } else {
            embeddings = w["embed_tokens.weight"]!.rows(MLXArray(ids))
        }
        var x = embeddings.reshaped(1, t, hidden).asType(.bfloat16) * MLXArray(Float(hidden).squareRoot()).asType(.bfloat16)
        var outs = [x]
        // causal + key padding (−1e9 additive, like ltx_core_mlx)
        var m = [Float](repeating: 0, count: t * t)
        for q in 0 ..< t { for k in 0 ..< t where k > q || !valid[k] { m[q * t + k] = -1e9 } }
        let mask = MLXArray(m, [1, 1, t, t]).asType(.bfloat16)
        let local = ropeTables(t, offset: positionOffset, theta: localTheta, scale: 1)
        let global = ropeTables(t, offset: positionOffset, theta: globalTheta, scale: globalScale)
        func rope(_ v: MLXArray, _ tab: (MLXArray, MLXArray)) -> MLXArray {
            let f = v.asType(.float32), h = f.split(parts: 2, axis: -1)
            return (f * tab.0 + concatenated([-h[1], h[0]], axis: -1) * tab.1).asType(v.dtype)
        }
        for i in 0 ..< layers {
            try RunCancellation.check()
            // eval(x) below finishes the GPU reads before these projections leave scope.
            let w = try streamed?.projections(i) ?? self.w
            let p = "layers.\(i)."
            let tab = (i + 1) % slidingPattern == 0 ? global : local
            let h = norm(x, p + "input_layernorm.weight")
            var q = w.linear(h, p + "self_attn.q_proj").reshaped(1, t, heads, headDim).transposed(0, 2, 1, 3)
            var k = w.linear(h, p + "self_attn.k_proj").reshaped(1, t, kvHeads, headDim).transposed(0, 2, 1, 3)
            let v = w.linear(h, p + "self_attn.v_proj").reshaped(1, t, kvHeads, headDim).transposed(0, 2, 1, 3)
            q = rope(norm(q, p + "self_attn.q_norm.weight"), tab)
            k = rope(norm(k, p + "self_attn.k_norm.weight"), tab)
            let a: MLXArray
            if FusedAttention.gemma {
                a = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / queryScale.squareRoot(),
                                                      mask: .array(mask.asType(q.dtype)))
            } else {
                // explicit attention (fallback)
                let rep = heads / kvHeads
                let kk = repeated(k, count: rep, axis: 1), vv = repeated(v, count: rep, axis: 1)
                let scores = matmul(q.asType(.float32), kk.asType(.float32).transposed(0, 1, 3, 2)) * (1 / queryScale.squareRoot()) + mask.asType(.float32)
                a = matmul(softmax(scores, axis: -1).asType(v.dtype), vv)
            }
            let r = w.linear(a.transposed(0, 2, 1, 3).reshaped(1, t, -1), p + "self_attn.o_proj")
            x = x + norm(r, p + "post_attention_layernorm.weight")
            let y = norm(x, p + "pre_feedforward_layernorm.weight")
            let f = w.linear(geluTanh(w.linear(y, p + "mlp.gate_proj")) * w.linear(y, p + "mlp.up_proj"), p + "mlp.down_proj")
            x = x + norm(f, p + "post_feedforward_layernorm.weight")
            eval(x)
            outs.append(x)
        }
        return outs
    }
}

/// Text feature extractor + video/audio embedding connectors (LTX-2.3 "V2": per-token RMS, registers).
public final class LTX2Connector {
    let w: [String: StoredWeight]
    let videoDim: Int, audioDim: Int, captionChannels = 3840
    let heads = 32

    public init(url: URL, projection: URL? = nil) throws {
        var weights = LTX2Checkpoint.isCheckpoint(url) ? try LTX2Checkpoint.connector(url) : try loadStoredWeights(url, stripPrefixes: ["connector."])
        // LTX-2.5: the text projection ships in text_encoder.safetensors
        if let projection {
            let extra = try loadStoredWeights(projection, stripPrefixes: ["text_encoder."],
                                              skipPrefixes: ["text_encoder.model.", "text_encoder.vision_model.", "text_encoder.audio_projector.",
                                                             "text_encoder.multi_modal_projector."])
            for (k, v) in extra where k.hasPrefix("text_embedding_projection.") { weights[k] = v }
        }
        for (k, v) in weights { if case .dense(let a) = v, a.dtype != .bfloat16 { weights[k] = .dense(a.asType(.bfloat16)) } }
        guard let ve = weights["text_embedding_projection.video_aggregate_embed.weight"] else {
            throw SDXLError.unsupported("Expected an LTX-2 connector: \(url.lastPathComponent)")
        }
        w = weights
        videoDim = ve.shape[0]
        audioDim = weights["text_embedding_projection.audio_aggregate_embed.weight"]!.shape[0]
        for v in w.values { v.evaluate() }
    }

    // A non-dense package can use the general loader, but is not eligible
    // for retention unless its resident size is known.
    var denseBytes: Int? {
        var size = 0
        for weight in w.values {
            guard case .dense(let array) = weight else { return nil }
            size += array.nbytes
        }
        return size
    }

    func lin(_ x: MLXArray, _ n: String) -> MLXArray { w.linear(x, n, bias: true) }

    func connector(_ x0: MLXArray, valid: Int, prefix p: String, dim: Int) -> MLXArray {
        // Gemma may omit masked positions. The multimodal connector still
        // needs the original number and ordering of learned register tokens.
        let t = max(LTX2TextEncoder.contextLength, x0.dim(1)), headDim = dim / heads
        // valid tokens to the front, the rest replaced by the tiled learnable registers
        let regs = w.vector(p + "learnable_registers", .bfloat16)  // [R, dim]
        let r = regs.dim(0)
        let tiled = tiled(regs, repetitions: [t / r + 1, 1])[..<t]
        var x = concatenated([x0[0, (x0.dim(1) - valid)...], tiled[valid...]], axis: 0).expandedDimensions(axis: 0).asType(.float32)
        // 1D split RoPE, positions 0..<T, max_pos 4096, theta 10000
        let numFreqs = dim / 2
        let idx = (0 ..< numFreqs).map { pow(Float(10000), numFreqs == 1 ? 0 : Float($0) / Float(numFreqs - 1)) * Float.pi / 2 }
        var fr = [Float](repeating: 0, count: t * numFreqs)
        for i in 0 ..< t { for f in 0 ..< numFreqs { fr[i * numFreqs + f] = idx[f] * (Float(i) / 4096 * 2 - 1) } }
        let fa = MLXArray(fr, [1, t, heads, headDim / 2]).transposed(0, 2, 1, 3)
        let rc = cos(fa), rs = sin(fa)
        let ones = MLXArray.ones([dim], dtype: .float32)
        var bi = 0
        while w[p + "transformer_1d_blocks.\(bi).attn1.to_q.weight"] != nil {
            let b = p + "transformer_1d_blocks.\(bi)."
            let h = MLXFast.rmsNorm(x, weight: ones, eps: 1e-6).asType(.bfloat16)
            var q = MLXFast.rmsNorm(lin(h, b + "attn1.to_q"), weight: w.vector(b + "attn1.q_norm.weight", .bfloat16), eps: 1e-5)
            var k = MLXFast.rmsNorm(lin(h, b + "attn1.to_k"), weight: w.vector(b + "attn1.k_norm.weight", .bfloat16), eps: 1e-5)
            let v = lin(h, b + "attn1.to_v").reshaped(1, t, heads, headDim).transposed(0, 2, 1, 3)
            q = LTX2Transformer.applyRope(q.reshaped(1, t, heads, headDim).transposed(0, 2, 1, 3), rc, rs)
            k = LTX2Transformer.applyRope(k.reshaped(1, t, heads, headDim).transposed(0, 2, 1, 3), rc, rs)
            var o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(headDim).squareRoot(), mask: .none)
            if w[b + "attn1.to_gate_logits.weight"] != nil {
                o = o * (2 * sigmoid(lin(h, b + "attn1.to_gate_logits"))).transposed(0, 2, 1).expandedDimensions(axis: -1)
            }
            x = x + lin(o.transposed(0, 2, 1, 3).reshaped(1, t, dim), b + "attn1.to_out.0").asType(.float32)
            let h2 = MLXFast.rmsNorm(x, weight: ones, eps: 1e-6).asType(.bfloat16)
            x = x + lin(geluTanh(lin(h2, b + "ff.net.0.proj")), b + "ff.net.2").asType(.float32)
            eval(x)
            bi += 1
        }
        return MLXFast.rmsNorm(x, weight: ones, eps: 1e-6)
    }

    /// Left-padded Gemma states to full-length video and audio conditioning.
    public func callAsFunction(_ states: [MLXArray], valid: Int, extraTokens: MLXArray? = nil) -> (MLXArray, MLXArray) {
        // per-token RMS over the hidden dim for every layer, stacked as d-major (d · L + l), padding zeroed
        let st = stacked(states.map { $0.asType(.float32) }, axis: -1)  // [1, T, D, L]
        let t = st.dim(1)
        // Shorter reductions can select a different Metal summation order.
        // Match the reference RMS, then project just the retained positions.
        let skip = max(0, LTX2TextEncoder.contextLength - t)
        let squared = st * st
        let full = skip == 0 ? squared : MLX.padded(squared, widths: [0, .init((skip, 0)), 0, 0])
        let means = full.mean(axis: 2, keepDims: true)
        let normed = st * rsqrt(means[0..., skip...] + 1e-6)
        let mask = MLXArray((0 ..< t).map { $0 >= t - valid ? Float(1) : 0 }).reshaped(1, t, 1)
        let flat = (normed.reshaped(1, t, -1) * mask).asType(.bfloat16)
        let ve = lin(flat * Float(Double(videoDim) / Double(captionChannels)).squareRoot(), "text_embedding_projection.video_aggregate_embed")
        let ae = lin(flat * Float(Double(audioDim) / Double(captionChannels)).squareRoot(), "text_embedding_projection.audio_aggregate_embed")
        eval(ve, ae)
        if let extra = extraTokens {
            // SDMLX ArcFace (BFS): valid text + identity tokens, left padded to a multiple of the register count, so
            // the connector sees [text, ID, registers]. Tokens are split into the video and audio widths.
            let r = w.vector("video_embeddings_connector.learnable_registers", .bfloat16).dim(0)
            let width = videoDim + audioDim
            var tok = extra.asType(.bfloat16)
            if tok.dim(-1) < width { tok = MLX.padded(tok, widths: [0, 0, .init((0, width - tok.dim(-1)))]) } else { tok = tok[0..., 0..., ..<width] }
            let n = valid + tok.dim(1)
            let length = (max(LTX2TextEncoder.contextLength, n) + r - 1) / r * r
            func join(_ e: MLXArray, _ part: MLXArray) -> MLXArray {
                concatenated([MLXArray.zeros([1, length - n, e.dim(-1)], dtype: e.dtype), e[0..., (t - valid)...], part.asType(e.dtype)], axis: 1)
            }
            let v = connector(join(ve, tok[0..., 0..., ..<videoDim]), valid: n, prefix: "video_embeddings_connector.", dim: videoDim)
            let a = connector(join(ae, tok[0..., 0..., videoDim...]), valid: n, prefix: "audio_embeddings_connector.", dim: audioDim)
            return (v, a)
        }
        let v = connector(ve, valid: valid, prefix: "video_embeddings_connector.", dim: videoDim)
        let a = connector(ae, valid: valid, prefix: "audio_embeddings_connector.", dim: audioDim)
        return (v, a)
    }
}

/// Gemma 3 (LTX-2.3) or Gemma 4 (LTX-2.5, inside the package) + connector for LTX-2 prompts.
public final class LTX2TextEncoder {
    let tokenizer: GemmaTokenizer
    let states: ([Int32], [Bool]) throws -> [MLXArray]
    let connector: LTX2Connector
    let gemma4: Bool
    static let contextLength = 1024
    public var maxLength: Int { Self.contextLength }

    public convenience init(gemmaDir: URL, connector: URL, tokenizer: GemmaTokenizer? = nil) throws {
        try self.init(gemmaDir: gemmaDir, connector: connector, tokenizer: tokenizer, cachedConnector: nil)
    }

    init(gemmaDir: URL, connector: URL, tokenizer: GemmaTokenizer?, cachedConnector: LTX2Connector?,
         streaming: GemmaBF16Layers? = nil) throws {
        self.tokenizer = try tokenizer ?? GemmaTokenizer(url: gemmaDir.appending(path: "tokenizer.json"))
        let g = try streaming.map { try Gemma3Text(streaming: $0) } ?? Gemma3Text(dir: gemmaDir, sparse: true)
        states = { try g.allHiddenStates($0, valid: $1, positionOffset: Self.contextLength - $0.count) }
        self.connector = try cachedConnector ?? LTX2Connector(url: connector)
        gemma4 = false
    }

    /// LTX-2.5 package: Gemma 4 tower, tokenizer and text projection inside the package. Tokens like the Suite's
    /// reference tokenizer: BOS added, truncated at the end.
    public init(ltx25Package dir: URL, tokenizer: GemmaTokenizer? = nil) throws {
        self.tokenizer = try tokenizer ?? GemmaTokenizer(url: dir.appending(path: "tokenizer.json"))
        let g = try Gemma4Text(package: dir)
        states = { g.allHiddenStates($0, valid: $1) }
        connector = try LTX2Connector(url: dir.appending(path: "connector.safetensors"), projection: dir.appending(path: "text_encoder.safetensors"))
        gemma4 = true
    }

    /// Keep the reference positions and skip only masked prefix tokens. The
    /// 64, 128 and 768 shapes changed rounding in same-seed comparisons.
    /// Gemma 4 retains its original fixed-length input.
    func input(_ prompt: String) -> (ids: [Int32], valid: Int) {
        var ids = tokenizer.encode(prompt.trimmingCharacters(in: .whitespacesAndNewlines))
        if ids.count > maxLength { ids = gemma4 ? Array(ids.prefix(maxLength)) : Array(ids.suffix(maxLength)) }
        let length: Int
        if gemma4 || ids.count > 512 { length = maxLength }
        else { length = ids.count <= 256 ? 256 : 512 }
        return (Array(repeating: tokenizer.pad, count: length - ids.count) + ids, ids.count)
    }

    public func encode(_ prompt: String, extraTokens: MLXArray? = nil) throws -> (MLXArray, MLXArray) {
        let (ids, valid) = input(prompt)
        let hs = try states(ids, ids.indices.map { $0 >= ids.count - valid })
        return connector(hs, valid: valid, extraTokens: extraTokens)
    }
}
