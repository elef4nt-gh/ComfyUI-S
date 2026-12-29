// Qwen4 MoE language model in MLX format (mlx_vlm qwen4_moe / qwen4_exp) for the prompt generator. Builds on Qwen35LM:
// same tokenizer, vision tower, gated DeltaNet and rotary embedding. New here: four parallel residual streams, mixture of
// experts, sparse attention beyond 2048 tokens, and an n-gram table that stays on disk (only the needed rows are read).

import Foundation
import MLX

final class Qwen4LM: Qwen35LM {
    /// test only: wrong table rows on purpose
    nonisolated(unsafe) static var debugHashShift: Int64 = 0
    private let streams: Int, experts: Int, indexHeads: Int, indexDim: Int, ratio: Int, topBlocks: Int
    private let ngramSize: Int, headsPerNgram: Int, pleKernel: Int, eos: Int64
    private let pleLayer: String
    private let table: Qwen4NgramTable
    private var multipliers: [Int64] = [], headSizes: [Int64] = [], headOffsets: [Int64] = []

    // state of the running generation (reset when a new prompt starts)
    private var context: [Int64] = []
    private var pleConv: MLXArray?
    private var prefixPLE: MLXArray?
    private var hasMTP = false
    private var indexKeys: [String: MLXArray] = [:]
    private var positionHistory: [[Float]] = [[], [], []]
    private var blockTables: (MLXArray, MLXArray)?

    override init(directory dir: URL) throws {
        guard let d = try? Data(contentsOf: dir.appending(path: "config.json")),
              let j = try JSONSerialization.jsonObject(with: d) as? [String: Any], let t = j["text_config"] as? [String: Any] else {
            throw SDXLError.unsupported("No Qwen 4 model in \(dir.lastPathComponent)")
        }
        func int(_ k: String, _ d: Int) -> Int { t[k] as? Int ?? d }
        streams = int("hc_count", 4); experts = int("num_experts_per_tok", 8)
        indexHeads = int("indexer_n_heads", 4); indexDim = int("indexer_head_dim", 128)
        ratio = int("indexer_compress_ratio", 4); topBlocks = int("indexer_budget", 2048) / int("indexer_compress_ratio", 4)
        ngramSize = int("ngram_size", 3); headsPerNgram = int("heads_per_ngram", 8); pleKernel = int("ple_conv_kernel_size", 4)
        eos = Int64(int("eos_token_id", 248044))
        guard let ple = t["ple_layer_ids"] as? [Int], ple.count == 1 else { throw SDXLError.unsupported("Qwen 4: unknown n-gram layer architecture") }
        pleLayer = "layers.\(ple[0] - 1)."
        table = try Qwen4NgramTable(directory: dir)
        try super.init(directory: dir)
        func ints(_ k: String) throws -> [Int64] {
            guard let a = w[pleLayer + "ple.ple_embedding." + k] else { throw SDXLError.unsupported("Qwen 4: missing \(k)") }
            return a.asArray(Int64.self)
        }
        multipliers = try ints("layer_multipliers")
        headSizes = try ints("ngram_heads_vocab_sizes")
        headOffsets = try ints("ngram_heads_offsets")
        let draft = w.filter { $0.key.hasPrefix("mtp.") }
        for key in draft.keys { w.removeValue(forKey: key) }
        // these norms are stored around zero
        for k in Array(w.keys) where [".hc_norm.weight", ".q_norm.weight", ".k_norm.weight", ".q_layernorm.weight", ".k_layernorm.weight",
                                      ".norm_key.weight", ".norm_query.weight", ".norm_conv.weight"].contains(where: k.hasSuffix) {
            w[k] = w[k]!.asType(.float32) + 1
            eval(w[k]!)
        }
        if let config = t["mtp"] as? [String: Any], ProcessInfo.processInfo.environment["COMFYSWIFT_QWEN4_MTP"] != "0" {
            hasMTP = prepareMTP(config, draft)
        }
    }

    override var deltaEps: Float { 1e-6 / Float(lHeadK) }
    override func deltaGate(_ z: MLXArray) -> MLXArray { sigmoid(z) }
    override var needsTokens: Bool { true }

    override func norm(_ x: MLXArray, _ key: String) -> MLXArray {
        MLXFast.rmsNorm(x.asType(.float32), weight: w[key]!, eps: eps).asType(x.dtype)
    }

    /// RMS norm of each residual stream on its own
    private func streamNorm(_ x: MLXArray, _ key: String) -> MLXArray {
        let y = x.asType(.float32).reshaped(1, -1, streams, hidden)
        let n = y * rsqrt(y.square().mean(axis: -1, keepDims: true) + eps) * w[key]!.reshaped(streams, hidden)
        return n.reshaped(x.shape).asType(x.dtype)
    }

    /// Reads the streams into one hidden state; `inject`: weights for writing the block's output back.
    private func mix(_ x: MLXArray, _ p: String) -> (MLXArray, inject: MLXArray?) {
        let t = x.dim(1)
        let n = streamNorm(x, p + "hc_norm.weight")
        let scale = Float(streams)
        let up = linear(silu(linear(n, p + "input_mix_weight_down") / scale), p + "input_mix_weight_up")
        let mixed = (sigmoid(up).reshaped(1, t, streams, hidden) * n.reshaped(1, t, streams, hidden)).mean(axis: -2)
        guard w[p + "block_inject_weight.weight"] != nil else { return (mixed, nil) }
        return (mixed, 2 * sigmoid(linear(n, p + "block_inject_weight") / scale))
    }

    private func write(_ x: MLXArray, _ branch: MLXArray, _ inject: MLXArray) -> MLXArray {
        x + (branch.expandedDimensions(axis: -2) * inject.expandedDimensions(axis: -1)).reshaped(x.shape)
    }

    private func expertLinear(_ x: MLXArray, _ base: String, _ index: MLXArray, sorted: Bool) -> MLXArray {
        gatherQuantizedMM(x, w[base + ".weight"]!, scales: w[base + ".scales"]!, biases: w[base + ".biases"], rhsIndices: index,
                          transpose: true, groupSize: quant(base).group, bits: quant(base).bits, mode: mode, sortedIndices: sorted)
    }

    private func mixtureOfExperts(_ x: MLXArray, _ p: String, separateRouting: Bool = false) -> MLXArray {
        let t = x.dim(1), k = experts
        // Batched gate projections can change the top experts at nearly tied scores.
        // Match single-token routing while keeping the expert computation batched.
        let router: MLXArray
        if separateRouting {
            router = concatenated((0 ..< t).map { i in linear(x[0..., i ..< (i + 1), 0...], p + "gate") }, axis: 1)
        } else {
            router = linear(x, p + "gate")
        }
        let gates = softmax(router.asType(.float32), axis: -1)
        let index = argPartition(-gates, kth: k - 1, axis: -1)[.ellipsis, ..<k]
        var scores = takeAlong(gates, index, axis: -1)
        scores = scores / scores.sum(axis: -1, keepDims: true)
        // tokens grouped by expert, so each expert's weights are read once
        let flat = index.reshaped(-1), order = argSort(flat), back = argSort(order)
        let xs = x.reshaped(t, 1, hidden).take(floorDivide(order, MLXArray(Int32(k))).asType(.int32), axis: 0)
        let ids = flat.take(order, axis: 0)
        let h = silu(expertLinear(xs, p + "switch_mlp.gate_proj", ids, sorted: true)) * expertLinear(xs, p + "switch_mlp.up_proj", ids, sorted: true)
        let y = expertLinear(h, p + "switch_mlp.down_proj", ids, sorted: true).take(back, axis: 0).reshaped(1, t, k, hidden)
        let routed = (y * scores.asType(y.dtype).expandedDimensions(axis: -1)).sum(axis: -2)
        let shared = linear(silu(linear(x, p + "shared_expert.gate_proj")) * linear(x, p + "shared_expert.up_proj"), p + "shared_expert.down_proj")
        return routed + sigmoid(linear(x, p + "shared_expert_gate")) * shared
    }

    /// Full attention up to the budget (2048 tokens), beyond it the best-scoring blocks of earlier tokens.
    override func attention(_ x: MLXArray, _ p: String, rope tables: (MLXArray, MLXArray), state: inout LayerState,
                            mask: MLXArray? = nil) -> MLXArray {
        let t = x.dim(1), start = state.length, total = start + t
        let qk = linear(x, p + "indexer.index_qk_proj").reshaped(1, t, indexHeads + 1, indexDim)
        let fresh = qk[0..., 0..., indexHeads, 0...]
        let keys = indexKeys[p].map { concatenated([$0, fresh], axis: 1) } ?? fresh
        indexKeys[p] = keys
        guard let blockTables else {
            return super.attention(x, p, rope: tables, state: &state)
        }
        let blocks = total / ratio
        let q = rotate(norm(qk[0..., 0..., ..<indexHeads, 0...], p + "indexer.q_layernorm.weight").transposed(0, 2, 1, 3), tables)
        let pooled = keys[0..., ..<(blocks * ratio), 0...].reshaped(1, 1, blocks, ratio, indexDim).asType(.float32).mean(axis: -2).asType(x.dtype)
        let k = rotate(norm(pooled, p + "indexer.k_layernorm.weight"), blockTables)
        var scores = maximum(matmul(q.asType(.float32), k.asType(.float32).transposed(0, 1, 3, 2)), MLXArray(Float(0))).sum(axis: 1)
        let ends = MLXArray(Int32(start + 1) ..< Int32(total + 1)).reshaped(1, t, 1)
        let complete = floorDivide(ends, MLXArray(Int32(ratio)))
        let valid = MLXArray(Int32(0) ..< Int32(blocks)).reshaped(1, 1, blocks) .< complete
        scores = MLX.where(valid, scores, MLXArray(-Float.infinity))
        let best = argPartition(-scores, kth: topBlocks - 1, axis: -1)[.ellipsis, ..<topBlocks]
        let chosen = putAlong(MLXArray.zeros([1, t, blocks], dtype: .bool), best, values: MLXArray(true), axis: -1) .&& valid
        let token = MLXArray(Int32(0) ..< Int32(total)).reshaped(1, 1, total)
        var selected = repeated(chosen, count: ratio, axis: -1)
        if blocks * ratio < total { selected = concatenated([selected, MLXArray.zeros([1, t, total - blocks * ratio], dtype: .bool)], axis: -1) }
        let causal = token .< ends
        let sparse = selected .|| (causal .&& (token .>= complete * Int32(ratio)))
        let allowed = MLX.where(complete .> Int32(topBlocks), sparse, causal)
        return super.attention(x, p, rope: tables, state: &state, mask: allowed.expandedDimensions(axis: 1))
    }

    /// Rows of the n-gram table for each token: hashes of the last two and three tokens (never across an end-of-text token).
    private func ngramRows(_ tokens: [Int32]) -> [Int64] {
        let history = context + tokens.map(Int64.init)
        let first = context.count
        context = Array(history.suffix(ngramSize - 1))
        var rows: [Int64] = []
        rows.reserveCapacity(tokens.count * headSizes.count)
        var segment = 0
        for i in 0 ..< history.count {
            if i > 0, history[i - 1] == eos { segment = i }
            guard i >= first else { continue }
            var hash = history[i] &* multipliers[0]
            for n in 1 ..< ngramSize {
                hash ^= (i - n >= segment ? history[i - n] : eos) &* multipliers[n]
                for h in (n - 1) * headsPerNgram ..< n * headsPerNgram {
                    let r = (hash &+ Self.debugHashShift) % headSizes[h]
                    rows.append((r < 0 ? r + headSizes[h] : r) + headOffsets[h])
                }
            }
        }
        return rows
    }

    private func ngramLayer(_ x: MLXArray, tokens: [Int32], verifying: Bool) -> MLXArray {
        let p = pleLayer + "ple.", t = x.dim(1)
        let e = MLXArray(table.read(ngramRows(tokens)), [1, t, headSizes.count * table.width]).asType(x.dtype)
        let keys = streamNorm(linear(e, p + "key_proj"), p + "norm_key.weight").reshaped(1, t, streams, hidden)
        let values = linear(e, p + "value_proj")
        let queries = streamNorm(x, p + "norm_query.weight").reshaped(1, t, streams, hidden)
        var gate = (keys * queries).sum(axis: -1, keepDims: true) / Float(hidden).squareRoot()
        gate = sign(gate) * sqrt(maximum(abs(gate), MLXArray(Float(1e-6)).asType(gate.dtype)))
        let gated = (sigmoid(gate) * values.expandedDimensions(axis: -2)).reshaped(x.shape)
        // depthwise causal convolution, dilation = n-gram size
        let normed = streamNorm(gated, p + "norm_conv.weight")
        let reach = (pleKernel - 1) * ngramSize, channels = streams * hidden
        let padded = concatenated([pleConv ?? MLXArray.zeros([1, reach, channels], dtype: x.dtype), normed], axis: 1)
        if verifying { prefixPLE = padded }
        pleConv = padded[0..., (padded.dim(1) - reach)...]
        let kernel = w[p + "conv1d.weight"]!.reshaped(channels, pleKernel).asType(.float32)
        var conv = MLXArray.zeros([1, t, channels], dtype: .float32)
        for j in 0 ..< pleKernel {
            conv = conv + padded[0..., j * ngramSize ..< j * ngramSize + t, 0...].asType(.float32) * kernel[0..., j].reshaped(1, 1, channels)
        }
        return gated + silu(conv).asType(x.dtype)
    }

    override func forward(_ input: MLXArray, positions: [[Float]], states: inout [LayerState], tokens: [Int32] = [], lazy: Bool = false) -> MLXArray {
        let x = forwardStreams(input, positions: positions, states: &states, tokens: tokens, denseOnly: false)
        return lastLogits(x, states: states, lazy: lazy)
    }

    private func forwardStreams(_ input: MLXArray, positions: [[Float]], states: inout [LayerState], tokens: [Int32],
                                denseOnly: Bool, verifying: Bool = false) -> MLXArray {
        let t = input.dim(1)
        if states[0].rec == nil {
            context = Array(repeating: eos, count: ngramSize - 1)
            pleConv = nil; indexKeys = [:]; positionHistory = [[], [], []]
        }
        for a in 0 ..< 3 { positionHistory[a] += positions[a] }
        let blocks = positionHistory[0].count / ratio
        blockTables = blocks > topBlocks ? ropeTables(positionHistory.map { p in (0 ..< blocks).map { p[$0 * ratio] } }, dtype: .float32) : nil
        let tables = ropeTables(positions, dtype: .float32)
        // FP32: in BF16 one pass and single steps drift apart (the routing to the experts flips)
        var x = concatenated(Array(repeating: input.asType(.float32), count: streams), axis: -1)
        for i in 0 ..< layers {
            let p = "layers.\(i)."
            if p == pleLayer { x = x + ngramLayer(x, tokens: tokens, verifying: verifying) }
            let a = mix(x, p + "attn_hyper_connection.")
            let full = (i + 1) % interval == 0
            let branch: MLXArray
            if !full {
                branch = deltaNet(a.0, p + "linear_attn.", state: &states[i], checkpointFirst: verifying)
            } else if denseOnly {
                branch = super.attention(a.0, p + "self_attn.", rope: tables, state: &states[i])
            } else {
                branch = attention(a.0, p + "self_attn.", rope: tables, state: &states[i])
            }
            x = write(x, branch, a.inject!)
            let m = mix(x, p + "mlp_hyper_connection.")
            x = write(x, mixtureOfExperts(m.0, p + "mlp.", separateRouting: verifying), m.inject!)
            if t > 1 && !verifying { eval(x) }
        }
        return x
    }

    private func lastLogits(_ x: MLXArray, states: [LayerState], lazy: Bool) -> MLXArray {
        let t = x.dim(1)
        let logits = linear(mix(x[0..., (t - 1)...], "hyper_connection_mixer.").0, "lm_head").reshaped(-1).asType(.float32)
        if !lazy {
            eval(logits)
            for s in states { if let r = s.rec { eval(r) }; if let k = s.k, let v = s.v { eval(k, v) } }
        }
        return logits
    }

    /// The model's own chat format (encoding_qwen4.py): the thinking effort is a system message of its own.
    override func chat(prompt: String, system: String, media: String, thinking: Bool) -> String {
        "<|im_start|>system\nReasoning effort is set to \(thinking ? "high" : "off").<|im_end|>\n"
            + (system.isEmpty ? "" : "<|im_start|>system\n\(system)<|im_end|>\n")
            + "<|im_start|>user\n\(media)\(prompt)<|im_end|>\n<|im_start|>assistant\n<think>" + (thinking ? "" : "</think>")
    }
}

// MARK: - Qwen 4 multi-token prediction

extension Qwen4LM {
    /// Enable only the shared-embedding, one-layer hybrid draft head. A missing or
    /// incompatible head must leave the ordinary decoder fully usable.
    private func prepareMTP(_ config: [String: Any], _ weights: [String: MLXArray]) -> Bool {
        guard config["num_hidden_layers"] as? Int == 1, config["layer_types"] as? [String] == ["full_attention"],
              config["hybrid"] as? Bool == true, config["mtp_use_dedicated_embeddings"] as? Bool != true,
              config["mtp_use_hidden_state_from_layer"] == nil || config["mtp_use_hidden_state_from_layer"] is NSNull,
              (config["rope_theta"] as? Double ?? ropeTheta) == ropeTheta,
              hidden == 2048, streams == 4, heads == 16, kvHeads == 2, headDim == 256, experts == 8,
              case .affine = mode else { return false }
        let p = "mtp.layers.0."
        var ready = [String: MLXArray]()
        func take(_ key: String, _ shape: [Int], _ dtype: DType = .bfloat16) -> Bool {
            guard let tensor = weights[key], tensor.shape == shape, tensor.dtype == dtype else { return false }
            ready[key] = tensor
            return true
        }
        func projection(_ key: String, _ rows: [Int], _ width: Int) -> Bool {
            let (group, bits) = quant(key)
            guard [4, 8].contains(bits), [64, 128].contains(group) else { return false }
            return take(key + ".weight", rows + [width * bits / 32], .uint32)
                && take(key + ".scales", rows + [width / group])
                && take(key + ".biases", rows + [width / group])
        }
        let mlp = p + "mlp.", attn = p + "self_attn."
        guard take("mtp.pre_fc_norm_embedding.weight", [hidden]), take("mtp.pre_fc_norm_hidden.weight", [streams * hidden]),
              projection("mtp.fc_embedding", [hidden], hidden), projection("mtp.fc_hidden", [hidden], hidden),
              take(attn + "q_norm.weight", [headDim]), take(attn + "k_norm.weight", [headDim]),
              projection(attn + "q_proj", [2 * heads * headDim], hidden), projection(attn + "o_proj", [hidden], heads * headDim),
              projection(attn + "k_proj", [kvHeads * headDim], hidden), projection(attn + "v_proj", [kvHeads * headDim], hidden),
              take(mlp + "gate.weight", [256, hidden]), projection(mlp + "shared_expert_gate", [1], hidden),
              projection(mlp + "switch_mlp.down_proj", [256, hidden], 512), projection(mlp + "shared_expert.down_proj", [hidden], 512)
        else { return false }
        for name in ["up_proj", "gate_proj"] {
            guard projection(mlp + "switch_mlp." + name, [256, 512], hidden),
                  projection(mlp + "shared_expert." + name, [512], hidden) else { return false }
        }
        for key in [p + "attn_hyper_connection.", p + "mlp_hyper_connection.", "mtp.hyper_connection_mixer."] {
            guard take(key + "hc_norm.weight", [streams * hidden]),
                  projection(key + "input_mix_weight_down", [256], streams * hidden),
                  projection(key + "input_mix_weight_up", [streams * hidden], 256),
                  key == "mtp.hyper_connection_mixer." || projection(key + "block_inject_weight", [streams], streams * hidden)
            else { return false }
        }
        for (key, tensor) in ready where key.contains("norm") { ready[key] = tensor.asType(.float32) + 1 }
        eval(Array(ready.values))
        w.merge(ready) { _, value in value }
        return true
    }

    /// The head consumes the previous target streams and the next confirmed
    /// input. Its own greedy prediction never advances the target sampler's RNG.
    private func propose(_ tokens: [Int32], hiddenStates: MLXArray, cache: inout LayerState) -> (Int32, MLXArray) {
        let t = tokens.count, p = "mtp.layers.0."
        let te = linear(norm(embed(tokens).asType(.float32), "mtp.pre_fc_norm_embedding.weight"), "mtp.fc_embedding")
        let h = norm(hiddenStates, "mtp.pre_fc_norm_hidden.weight").reshaped(1, t * streams, hidden)
        let prev = linear(h, "mtp.fc_hidden").reshaped(1, t, streams, hidden)
        var x = (prev + te.expandedDimensions(axis: 2)).reshaped(1, t, streams * hidden)
        let positions = (cache.length ..< (cache.length + t)).map { Float($0) }
        let rope = ropeTables([positions, positions, positions], dtype: .float32)
        let a = mix(x, p + "attn_hyper_connection.")
        x = write(x, super.attention(a.0, p + "self_attn.", rope: rope, state: &cache), a.inject!)
        let m = mix(x, p + "mlp_hyper_connection.")
        x = write(x, mixtureOfExperts(m.0, p + "mlp."), m.inject!)
        let logits = linear(mix(x[0..., (t - 1)...], "mtp.hyper_connection_mixer.").0, "lm_head")
        return (argMax(logits.reshaped(-1), axis: -1).item(Int32.self), x[0..., (t - 1)...])
    }

    func generateWithMTP(_ input: MLXArray, ids: [Int32], positions: [[Float]], start: Float,
                         states: inout [LayerState], sampling: TextSampling, maxTokens: Int,
                         progress: (Int, Int) -> Bool) throws -> String? {
        guard hasMTP, sampling.mtpDepth > 0, maxTokens > 1 else {
            sampling.onMTP?(0, 0, 0)
            return nil
        }
        let depth = min(sampling.mtpDepth, 5)
        // Keep index keys from the first input whenever the actual sequence
        // could cross the sparse-attention boundary during generation.
        let denseOnly = maxTokens <= topBlocks * ratio - ids.count
        var accepted = 0, checks = 0
        defer {
            prefixPLE = nil
            indexKeys.removeAll()
            blockTables = nil
            sampling.onMTP?(depth, accepted, checks)
            if ProcessInfo.processInfo.environment["QWEN35_TIMING"] != nil {
                FileHandle.standardError.write(Data("Qwen 4 MTP: accepted \(accepted)/\(checks) proposals\n".utf8))
            }
        }
        var previous = forwardStreams(input, positions: positions, states: &states, tokens: ids, denseOnly: denseOnly)
        let initial = lastLogits(previous, states: states, lazy: false)
        MLXRandom.seed(sampling.seed)
        var output = [Int32]()
        let size = initial.dim(0)
        var seen: MLXArray?
        if sampling.doSample && (sampling.repetitionPenalty != 1 || sampling.presencePenalty != 0) {
            var mask = [Bool](repeating: false, count: size)
            for id in ids where mask.indices.contains(Int(id)) { mask[Int(id)] = true }
            seen = MLXArray(mask)
        }
        let vocabulary = MLXArray(0 ..< size).asType(.int32)
        func emit(_ logits: MLXArray) throws -> Int32? {
            let y = sampleGPU(logits, sampling, seen: seen)
            let id = y.item(Int32.self)
            if stopIDs.contains(id) { return nil }
            output.append(id)
            if !progress(output.count, maxTokens) { throw SDXLError.interrupted }
            if output.count == maxTokens { return nil }
            if let mask = seen { seen = mask .|| (vocabulary .== y) }
            return id
        }
        guard var current = try emit(initial) else { return tokenizer.decode(output) }
        var next = Array(ids.dropFirst()) + [current]
        var pos = start, cache = LayerState()
        generation: while output.count < maxTokens {
            let count = min(depth, maxTokens - output.count)
            var inputs = [current]
            var draft = propose(next, hiddenStates: previous, cache: &cache)
            inputs.append(draft.0)
            for _ in 1 ..< count {
                draft = propose([draft.0], hiddenStates: draft.1, cache: &cache)
                inputs.append(draft.0)
            }
            // Only the first draft call consumed confirmed target streams.
            // Replace speculative draft states with real ones next iteration.
            cache.length -= count - 1
            let pp = inputs.indices.map { pos + Float($0) }
            let oldContext = context
            let h = forwardStreams(embed(inputs), positions: [pp, pp, pp], states: &states,
                                   tokens: inputs, denseOnly: denseOnly, verifying: true)
            let scores = linear(mix(h, "hyper_connection_mixer.").0, "lm_head").reshaped(inputs.count, -1).asType(.float32)
            var used = 0
            for i in inputs.indices {
                guard let token = try emit(scores[i]) else { break generation }
                used += 1
                if i < count {
                    checks += 1
                    if token == inputs[i + 1] {
                        accepted += 1
                        continue
                    }
                }
                current = token
                break
            }
            let discarded = inputs.count - used
            if discarded > 0 {
                // All model histories must end at the same confirmed prefix.
                // KV storage is preallocated; the sparse index is append-only.
                for j in states.indices {
                    if states[j].length > 0 { states[j].length -= discarded }
                    if let tape = states[j].prefixRec, let conv = states[j].prefixConv {
                        states[j].rec = tape[(used - 1) ..< used]
                        states[j].conv = conv[0..., used ..< (used + convKernel - 1), 0...]
                    }
                }
                for j in positionHistory.indices { positionHistory[j].removeLast(discarded) }
                if !denseOnly {
                    let end = positionHistory[0].count
                    for key in Array(indexKeys.keys) {
                        indexKeys[key] = indexKeys[key]![0..., ..<end, 0...]
                    }
                }
                context = Array((oldContext + inputs.prefix(used).map(Int64.init)).suffix(ngramSize - 1))
                let reach = (pleKernel - 1) * ngramSize
                pleConv = prefixPLE![0..., used ..< (used + reach), 0...]
            }
            next = Array(inputs[1 ..< used]) + [current]
            previous = h[0..., ..<used, 0...]
            pos += Float(used)
        }
        return tokenizer.decode(output)
    }
}

/// The quantized n-gram table of Qwen 4 (160 million rows, 13 GB): memory-mapped, rows are read and unpacked on the CPU.
final class Qwen4NgramTable {
    let width: Int
    private struct Part { let file: Data; let offset: Int; let rowBytes: Int }
    private var weights: [Part] = [], scales: [Part] = [], biases: [Part] = []
    private let rowsPerShard: Int, group: Int

    init(directory dir: URL) throws {
        guard let d = try? Data(contentsOf: dir.appending(path: "model.safetensors.index.json")),
              let map = (try JSONSerialization.jsonObject(with: d) as? [String: Any])?["weight_map"] as? [String: String],
              let any = map.keys.first(where: { $0.contains(".ngram_embedding.shards.0.weight") }) else {
            throw SDXLError.unsupported("Qwen 4: missing n-gram table in \(dir.lastPathComponent)")
        }
        let base = String(any.dropLast("0.weight".count))
        var files: [String: (data: Data, start: Int, header: [String: Any])] = [:]
        func part(_ key: String) throws -> (Part, [Int]) {
            guard let name = map[key] else { throw SDXLError.unsupported("Qwen 4: missing \(key)") }
            if files[name] == nil {
                let data = try Data(contentsOf: dir.appending(path: name), options: .alwaysMapped)
                let n = Int(data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) })
                guard let h = try JSONSerialization.jsonObject(with: data.subdata(in: 8 ..< 8 + n)) as? [String: Any] else {
                    throw SDXLError.unsupported("Qwen 4: cannot read \(name)")
                }
                files[name] = (data, 8 + n, h)
            }
            let f = files[name]!
            guard let e = f.header[key] as? [String: Any], let shape = e["shape"] as? [Int], let o = e["data_offsets"] as? [Int] else {
                throw SDXLError.unsupported("Qwen 4: missing \(key)")
            }
            return (Part(file: f.data, offset: f.start + o[0], rowBytes: (o[1] - o[0]) / shape[0]), shape)
        }
        var rows = 0, words = 0, groups = 0, n = 0
        while map[base + "\(n).weight"] != nil {
            let (a, sa) = try part(base + "\(n).weight"), (b, sb) = try part(base + "\(n).scales"), (c, _) = try part(base + "\(n).biases")
            guard n == 0 || sa[0] == rows else { throw SDXLError.unsupported("Qwen 4: mismatched n-gram table parts") }
            rows = sa[0]; words = sa[1]; groups = sb[1]
            weights.append(a); scales.append(b); biases.append(c)
            n += 1
        }
        rowsPerShard = rows
        width = words * 8  // 4 bits per value
        group = width / groups
    }

    /// Unpacked rows one after another, read in parallel (each one is a separate place on the disk).
    func read(_ rows: [Int64]) -> [Float] {
        let width = width, group = group
        return [Float](unsafeUninitializedCapacity: rows.count * width) { out, count in
            let target = UncheckedSendableBox(out.baseAddress!)
            DispatchQueue.concurrentPerform(iterations: rows.count) { i in
                let shard = Int(rows[i]) / rowsPerShard, row = Int(rows[i]) % rowsPerShard
                func half(_ p: Part, _ g: Int) -> Float {
                    p.file.withUnsafeBytes { Float(bitPattern: UInt32($0.loadUnaligned(fromByteOffset: p.offset + row * p.rowBytes + 2 * g, as: UInt16.self)) << 16) }
                }
                let w = weights[shard]
                w.file.withUnsafeBytes { raw in
                    let src = raw.baseAddress! + w.offset + row * w.rowBytes
                    for g in 0 ..< width / group {
                        let s = half(scales[shard], g), b = half(biases[shard], g)
                        for k in g * group ..< (g + 1) * group {
                            let byte = src.load(fromByteOffset: k / 2, as: UInt8.self)
                            target.value[i * width + k] = Float(k % 2 == 0 ? byte & 15 : byte >> 4) * s + b
                        }
                    }
                }
            }
            count = rows.count * width
        }
    }
}

private struct UncheckedSendableBox: @unchecked Sendable {
    let value: UnsafeMutablePointer<Float>
    init(_ v: UnsafeMutablePointer<Float>) { value = v }
}
