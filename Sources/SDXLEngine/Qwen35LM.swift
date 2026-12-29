// Qwen3.5 / Qwen3.8 language model in MLX format (mlx_vlm qwen3_5): the prompt enhancers of the SDMLX Suite
// (text_encoders/Qwen3.5-*-MLX-*, Qwen3.8-27B-...-MLX-4bit.sdmlx). Hybrid stack: three gated-DeltaNet layers, then
// one gated full-attention layer; quantized linears (affine 4-bit or MXFP4), tied or separate LM head.
// Text only for now (the vision tower of these packages is not used yet).

import Foundation
import MLX

public class Qwen35LM {
    var w: [String: MLXArray]
    public let tokenizer: QwenTokenizer
    let layers: Int, hidden: Int, heads: Int, kvHeads: Int, headDim: Int, ropeDim: Int
    let ropeTheta: Double, eps: Float
    let lHeadsK: Int, lHeadsV: Int, lHeadK: Int, lHeadV: Int, convKernel: Int
    let interval: Int
    let groupSize: Int, bits: Int, mode: QuantizationMode
    /// group size and bits of single layers that differ from the package default
    private var perLayer: [String: (group: Int, bits: Int)] = [:]
    let tied: Bool
    let stopIDs: Set<Int32>
    let directory: URL
    let mropeSection: [Int]
    let imageToken: Int32
    private var vision: Qwen3VLVision?

    public static func isModel(_ dir: URL) -> Bool {
        guard let d = try? Data(contentsOf: dir.appending(path: "config.json")),
              let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return false }
        return ["qwen3_5", "qwen4_moe"].contains(j["model_type"] as? String ?? "")
    }

    /// The right class for the package (Qwen 3.5 / 3.8 or Qwen 4).
    public static func load(directory dir: URL) throws -> Qwen35LM {
        let type = (try? Data(contentsOf: dir.appending(path: "config.json")))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }?["model_type"] as? String
        return type == "qwen4_moe" ? try Qwen4LM(directory: dir) : try Qwen35LM(directory: dir)
    }

    public init(directory dir: URL) throws {
        guard let d = try? Data(contentsOf: dir.appending(path: "config.json")),
              let j = try JSONSerialization.jsonObject(with: d) as? [String: Any], Self.isModel(dir),
              let t = j["text_config"] as? [String: Any] else {
            throw SDXLError.unsupported("No Qwen 3.5 model in \(dir.lastPathComponent)")
        }
        func int(_ k: String, _ d: Int) -> Int { t[k] as? Int ?? d }
        layers = int("num_hidden_layers", 32); hidden = int("hidden_size", 4096)
        heads = int("num_attention_heads", 16); kvHeads = int("num_key_value_heads", 4); headDim = int("head_dim", 256)
        lHeadsK = int("linear_num_key_heads", 16); lHeadsV = int("linear_num_value_heads", 32)
        lHeadK = int("linear_key_head_dim", 128); lHeadV = int("linear_value_head_dim", 128)
        convKernel = int("linear_conv_kernel_dim", 4); interval = int("full_attention_interval", 4)
        eps = Float(t["rms_norm_eps"] as? Double ?? 1e-6)
        let rope = t["rope_parameters"] as? [String: Any] ?? [:]
        ropeTheta = rope["rope_theta"] as? Double ?? 10_000_000
        let partial = rope["partial_rotary_factor"] as? Double ?? t["partial_rotary_factor"] as? Double ?? 0.25
        ropeDim = Int(Double(headDim) * partial)
        mropeSection = rope["mrope_section"] as? [Int] ?? [11, 11, 10]
        imageToken = Int32(j["image_token_id"] as? Int ?? 248056)
        directory = dir
        tied = (t["tie_word_embeddings"] as? Bool) ?? (j["tie_word_embeddings"] as? Bool) ?? false
        let q = j["quantization"] as? [String: Any] ?? j["quantization_config"] as? [String: Any] ?? [:]
        groupSize = q["group_size"] as? Int ?? 64
        bits = q["bits"] as? Int ?? 4
        mode = (q["mode"] as? String) == "mxfp4" ? .mxfp4 : .affine
        for (k, v) in q {
            guard let v = v as? [String: Any], let b = v["bits"] as? Int, let g = v["group_size"] as? Int else { continue }
            perLayer[k.replacingOccurrences(of: "language_model.model.", with: "").replacingOccurrences(of: "language_model.", with: "")] = (g, b)
        }
        var stops: Set<Int32> = []
        if let e = t["eos_token_id"] as? Int { stops.insert(Int32(e)) }
        if let g = try? Data(contentsOf: dir.appending(path: "generation_config.json")),
           let gj = try? JSONSerialization.jsonObject(with: g) as? [String: Any] {
            if let e = gj["eos_token_id"] as? Int { stops.insert(Int32(e)) }
            if let es = gj["eos_token_id"] as? [Int] { for e in es { stops.insert(Int32(e)) } }
        }
        tokenizer = try QwenTokenizer(tokenizerJSON: dir.appending(path: "tokenizer.json"))
        for s in ["<|im_end|>", "<|endoftext|>"] { if let id = tokenizer.token(s) { stops.insert(id) } }
        stopIDs = stops
        // Keep the optional Qwen 4 draft head lazy until its layout has been checked.
        var draft: [String: MLXArray] = [:]
        let includeDraft = j["model_type"] as? String == "qwen4_moe" && t["mtp"] != nil
        let shards = ((try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == "safetensors" && $0.lastPathComponent.hasPrefix("model") }
        guard !shards.isEmpty else { throw SDXLError.unsupported("No weights in \(dir.lastPathComponent)") }
        var arrays: [String: MLXArray] = [:]
        for f in shards {
            // the n-gram table of Qwen 4 (13 GB) stays on disk
            for (k, v) in try loadArrays(url: f) where !k.contains(".ngram_embedding.") {
                if k.hasPrefix("language_model.model.") { arrays[String(k.dropFirst("language_model.model.".count))] = v }
                else if k.hasPrefix("language_model.lm_head.") { arrays[String(k.dropFirst("language_model.".count))] = v }
                else if k.hasPrefix("model.language_model.") { arrays[String(k.dropFirst("model.language_model.".count))] = v }
                else if k.hasPrefix("lm_head.") { arrays[k] = v }
                else if includeDraft && k.hasPrefix("mtp.") { draft[k] = v }
            }
        }
        guard arrays["embed_tokens.weight"] != nil else { throw SDXLError.unsupported("Qwen 3.5: missing embed_tokens") }
        w = arrays
        eval(Array(w.values))
        w.merge(draft) { original, _ in original }
    }

    // MARK: building blocks

    func linear(_ x: MLXArray, _ base: String) -> MLXArray {
        let weight = w[base + ".weight"]!
        if let scales = w[base + ".scales"] {
            return quantizedMatmul(x, weight, scales: scales, biases: w[base + ".biases"], transpose: true,
                                   groupSize: quant(base).group, bits: quant(base).bits, mode: mode)
        }
        return matmul(x, weight.T)
    }

    func quant(_ base: String) -> (group: Int, bits: Int) { perLayer[base] ?? (groupSize, bits) }

    func embed(_ ids: [Int32]) -> MLXArray { embed(MLXArray(ids)) }

    func embed(_ idx: MLXArray) -> MLXArray {
        let weight = w["embed_tokens.weight"]!
        if let scales = w["embed_tokens.scales"] {
            return dequantized(weight.take(idx, axis: 0), scales: scales.take(idx, axis: 0),
                               biases: w["embed_tokens.biases"]?.take(idx, axis: 0),
                               groupSize: quant("embed_tokens").group, bits: quant("embed_tokens").bits, mode: mode).expandedDimensions(axis: 0)
        }
        return weight.take(idx, axis: 0).expandedDimensions(axis: 0)
    }

    func norm(_ x: MLXArray, _ key: String) -> MLXArray { MLXFast.rmsNorm(x, weight: w[key]!, eps: eps) }

    func silu(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }

    /// Differences between the model generations (see Qwen4LM)
    var deltaEps: Float { 1e-6 }
    func deltaGate(_ z: MLXArray) -> MLXArray { silu(z) }
    /// true: `forward` needs the token ids on the CPU, so generation reads each token before the next step
    var needsTokens: Bool { false }

    func chat(prompt: String, system: String, media: String, thinking: Bool) -> String {
        (system.isEmpty ? "" : "<|im_start|>system\n\(system)<|im_end|>\n")
            + "<|im_start|>user\n\(media)\(prompt)<|im_end|>\n<|im_start|>assistant\n" + (thinking ? "" : "<think>\n</think>\n")
    }

    struct LayerState {
        // Per-position checkpoints for rolling back unconfirmed Qwen 4 proposals.
        var prefixConv: MLXArray?, prefixRec: MLXArray?
        var conv: MLXArray?  // last kernel-1 conv inputs [1, k-1, C]
        var rec: MLXArray?  // [1, Hv, Dv, Dk] FP32
        var k: MLXArray?, v: MLXArray?  // [1, kvHeads, capacity, D], filled up to `length` (grows in blocks of 256)
        var length = 0
    }

    // mlx_lm gated_delta kernel (one simdgroup row per value channel, state in registers)
    static let deltaKernel = MLXFast.metalKernel(
        name: "qwen35_gated_delta_step", inputNames: ["q", "k", "v", "g", "beta", "state_in", "T"],
        outputNames: ["y", "state_out"], source: """
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;
        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;
        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;
        for (int t = 0; t < T; ++t) {
          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * g_[hv_idx];
            kv_mem += state[i] * k_[s_idx];
          }
          kv_mem = simd_sum(kv_mem);
          auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + k_[s_idx] * delta;
            out += state[i] * q_[s_idx];
          }
          out = simd_sum(out);
          if (thread_index_in_simdgroup == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }
          if (record) {
            for (int i = 0; i < n_per_t; ++i) {
              o_state[t*Hv*Dv*Dk+n_per_t*dk_idx+i] = static_cast<StT>(state[i]);
            }
          }
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          if (!record) o_state[s_idx] = static_cast<StT>(state[i]);
        }
        """)

    func deltaNet(_ x: MLXArray, _ p: String, state: inout LayerState, checkpointFirst: Bool = false) -> MLXArray {
        let t = x.dim(1)
        let keyDim = lHeadsK * lHeadK, valueDim = lHeadsV * lHeadV, convDim = 2 * keyDim + valueDim
        let mixed = linear(x, p + "in_proj_qkv")
        let z = linear(x, p + "in_proj_z").reshaped(1, t, lHeadsV, lHeadV)
        let bGate = linear(x, p + "in_proj_b"), aGate = linear(x, p + "in_proj_a")
        let history = state.conv ?? MLXArray.zeros([1, convKernel - 1, convDim], dtype: x.dtype)
        let padded = concatenated([history, mixed], axis: 1)
        if checkpointFirst { state.prefixConv = padded }
        state.conv = padded[0..., (padded.dim(1) - (convKernel - 1))...]
        // depthwise causal conv, weight [C, k, 1] (MLX layout)
        let kw = w[p + "conv1d.weight"]!.reshaped(convDim, convKernel)
        var conv = MLXArray.zeros([1, t, convDim], dtype: .float32)
        for j in 0 ..< convKernel {
            conv = conv + padded[0..., j ..< j + t, 0...].asType(.float32) * kw[0..., j].asType(.float32).reshaped(1, 1, convDim)
        }
        let convOut = silu(conv.asType(x.dtype))
        let parts = convOut.split(indices: [keyDim, 2 * keyDim], axis: -1)
        let invScale = Float(1 / Double(lHeadK).squareRoot())
        let ones = MLXArray.ones([lHeadK], dtype: convOut.dtype)
        let q = (invScale * invScale) * MLXFast.rmsNorm(parts[0].reshaped(1, t, lHeadsK, lHeadK), weight: ones, eps: deltaEps)
        let k = invScale * MLXFast.rmsNorm(parts[1].reshaped(1, t, lHeadsK, lHeadK), weight: ones, eps: deltaEps)
        let v = parts[2].reshaped(1, t, lHeadsV, lHeadV)
        let aLog = w[p + "A_log"]!.asType(.float32)
        let g = exp(-exp(aLog) * softplus(aGate + w[p + "dt_bias"]!))
        let beta = sigmoid(bGate)
        let rec = state.rec ?? MLXArray.zeros([1, lHeadsV, lHeadV, lHeadK], dtype: .float32)
        let outs = Self.deltaKernel(
            [q, k, v, g, beta, rec, MLXArray(Int32(t))],
            template: [("InT", q.dtype), ("StT", DType.float32), ("Dk", lHeadK), ("Dv", lHeadV), ("Hk", lHeadsK), ("Hv", lHeadsV),
                       ("record", checkpointFirst)],
            grid: (32, lHeadV, lHeadsV), threadGroup: (32, 4, 1),
            outputShapes: [[1, t, lHeadsV, lHeadV], checkpointFirst ? [t, lHeadsV, lHeadV, lHeadK] : rec.shape],
            outputDTypes: [q.dtype, .float32])
        if checkpointFirst {
            state.prefixRec = outs[1]
            state.rec = outs[1][(t - 1)...]
        } else {
            state.rec = outs[1]
        }
        // gated RMS norm: rms_norm(out) * silu(z), FP32
        let normed = MLXFast.rmsNorm(outs[0], weight: w[p + "norm.weight"]!, eps: eps).asType(.float32)
        let gated = (deltaGate(z.asType(.float32)) * normed).asType(x.dtype)
        return linear(gated.reshaped(1, t, -1), p + "out_proj")
    }

    func softplus(_ x: MLXArray) -> MLXArray { logAddExp(x, MLXArray(Float(0)).asType(x.dtype)) }

    /// interleaved M-RoPE angles for positions [3, t] (temporal, height, width): mlx_vlm position selector
    func ropeTables(_ pos: [[Float]], dtype: DType) -> (MLXArray, MLXArray) {
        let half = ropeDim / 2, t = pos[0].count
        let inv = (0 ..< half).map { Float(1 / pow(ropeTheta, Double(2 * $0) / Double(ropeDim))) }
        var axis = [Int](repeating: 0, count: half)
        for (dim, offset) in [(1, 1), (2, 2)] {
            var idx = offset
            while idx < min(mropeSection[dim] * 3, half) { axis[idx] = dim; idx += 3 }
        }
        var f = [Float](repeating: 0, count: t * half)
        for i in 0 ..< t { for d in 0 ..< half { f[i * half + d] = pos[axis[d]][i] * inv[d] } }
        let freqs = MLXArray(f, [t, half])
        let emb = concatenated([freqs, freqs], axis: -1)
        return (cos(emb).asType(dtype), sin(emb).asType(dtype))
    }

    func rotate(_ a: MLXArray, _ tables: (MLXArray, MLXArray)) -> MLXArray {
        let rot = a[.ellipsis, ..<ropeDim], pass = a[.ellipsis, ropeDim...]
        let h = rot.split(parts: 2, axis: -1)
        let r = rot * tables.0.asType(a.dtype) + concatenated([-h[1], h[0]], axis: -1) * tables.1.asType(a.dtype)
        return concatenated([r.asType(a.dtype), pass], axis: -1)
    }

    func attention(_ x: MLXArray, _ p: String, rope tables: (MLXArray, MLXArray), state: inout LayerState,
                   mask: MLXArray? = nil) -> MLXArray {
        let t = x.dim(1)
        let qg = linear(x, p + "q_proj").reshaped(1, t, heads, 2 * headDim).split(parts: 2, axis: -1)
        let gate = qg[1].reshaped(1, t, -1)
        var q = norm(qg[0], p + "q_norm.weight").transposed(0, 2, 1, 3)
        var k = norm(linear(x, p + "k_proj").reshaped(1, t, kvHeads, headDim), p + "k_norm.weight").transposed(0, 2, 1, 3)
        var v = linear(x, p + "v_proj").reshaped(1, t, kvHeads, headDim).transposed(0, 2, 1, 3)
        // partial rotary (first ropeDim channels, half split)
        q = rotate(q, tables); k = rotate(k, tables)
        // preallocated KV cache like mlx_lm (no full copy per generated token)
        let start = state.length, end = start + t
        if state.k == nil || state.k!.dim(2) < end {
            let cap = (end + 255) / 256 * 256
            var nk = MLXArray.zeros([1, kvHeads, cap, headDim], dtype: k.dtype), nv = MLXArray.zeros([1, kvHeads, cap, headDim], dtype: v.dtype)
            if let ok = state.k, let ov = state.v, start > 0 {
                nk[0..., 0..., ..<start, 0...] = ok[0..., 0..., ..<start, 0...]
                nv[0..., 0..., ..<start, 0...] = ov[0..., 0..., ..<start, 0...]
            }
            state.k = nk; state.v = nv
        }
        state.k![0..., 0..., start ..< end, 0...] = k
        state.v![0..., 0..., start ..< end, 0...] = v
        state.length = end
        k = state.k![0..., 0..., ..<end, 0...]
        v = state.v![0..., 0..., ..<end, 0...]
        let scale = 1 / Float(headDim).squareRoot()
        let o: MLXArray
        if let mask {
            o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .array(mask))
        } else if t <= 1024 || FusedAttention.enabled {
            o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: t > 1 ? .causal : .none)
        } else {
            // fallback: explicit attention in query blocks (FP32 scores, causal)
            let total = k.dim(2), rep = heads / kvHeads
            let kk = (rep > 1 ? repeated(k, count: rep, axis: 1) : k).asType(.float32)
            let vv = rep > 1 ? repeated(v, count: rep, axis: 1) : v
            var parts: [MLXArray] = []
            var s0 = 0
            while s0 < t {
                let n = min(512, t - s0)
                let qp = MLXArray((total - t + s0) ..< (total - t + s0 + n)).reshaped(n, 1), kp = MLXArray(0 ..< total).reshaped(1, total)
                let mask = MLX.where(kp .> qp, MLXArray(Float(-1e30)), MLXArray(Float(0))).reshaped(1, 1, n, total)
                let sc = matmul(q[0..., 0..., s0 ..< s0 + n].asType(.float32), kk.transposed(0, 1, 3, 2)) * scale + mask
                parts.append(matmul(softmax(sc, axis: -1).asType(vv.dtype), vv))
                s0 += n
            }
            o = concatenated(parts, axis: 2)
        }
        return linear(o.transposed(0, 2, 1, 3).reshaped(1, t, -1) * sigmoid(gate), p + "o_proj")
    }

    /// next-token logits [vocab] FP32 for the input embeddings [1, t, hidden] at M-RoPE positions [3][t]
    func forward(_ input: MLXArray, positions: [[Float]], states: inout [LayerState], tokens: [Int32] = [], lazy: Bool = false) -> MLXArray {
        var x = input
        let t = x.dim(1)
        let tables = ropeTables(positions, dtype: .float32)
        for i in 0 ..< layers {
            let p = "layers.\(i)."
            let h = norm(x, p + "input_layernorm.weight")
            let full = (i + 1) % interval == 0
            x = x + (full ? attention(h, p + "self_attn.", rope: tables, state: &states[i])
                          : deltaNet(h, p + "linear_attn.", state: &states[i]))
            let y = norm(x, p + "post_attention_layernorm.weight")
            x = x + linear(silu(linear(y, p + "mlp.gate_proj")) * linear(y, p + "mlp.up_proj"), p + "mlp.down_proj")
            if t > 1 { eval(x) }
        }
        let last = norm(x[0..., (t - 1)...], "norm.weight")
        let logits = (w["lm_head.weight"] != nil && !tied ? linear(last, "lm_head") : linear(last, "embed_tokens"))
            .reshaped(-1).asType(.float32)
        if lazy { return logits }
        eval(logits)
        for s in states { if let r = s.rec { eval(r) }; if let k = s.k, let v = s.v { eval(k, v) } }
        return logits
    }

    /// Comfy sampling order on the GPU (mlx_vlm reference_sampler): penalties over `seen`, temperature, top-k,
    /// min-p, top-p, categorical. Greedy: argmax. Returns the token as a lazy [1] int32 array.
    func sampleGPU(_ logits: MLXArray, _ s: TextSampling, seen: MLXArray?) -> MLXArray {
        guard s.doSample else { return argMax(logits, axis: -1, keepDims: true).asType(.int32) }
        var l = logits
        if let seen, s.repetitionPenalty != 1 || s.presencePenalty != 0 {
            var pen = l
            if s.repetitionPenalty != 1 { pen = MLX.where(l .< 0, l * s.repetitionPenalty, l / s.repetitionPenalty) }
            pen = pen - s.presencePenalty
            l = MLX.where(seen, pen, l)
        }
        var values = l / s.temperature
        var order = argSort(-values, axis: -1)
        if s.topK > 0 && s.topK < values.dim(0) { order = order[..<s.topK] }
        values = values.take(order, axis: 0)
        let negInf = MLXArray(-Float.infinity)
        if s.minP > 0 {
            let p = softmax(values, axis: -1)
            values = MLX.where(p .< s.minP * p.max(), negInf, values)
        }
        if s.topP < 1 {
            let remove = (cumsum(softmax(values, axis: -1), axis: -1) .> s.topP) .&& (MLXArray(0 ..< values.dim(0)) .> 0)
            values = MLX.where(remove, negInf, values)
        }
        let choice = MLXRandom.categorical(values.expandedDimensions(axis: 0))
        return order.take(choice.reshaped(1), axis: 0).asType(.int32)
    }

    /// The vision tower of the package (MLX layout, quantized linears dequantized once)
    func visionTower() throws -> Qwen3VLVision {
        if let v = vision { return v }
        var raw: [String: MLXArray] = [:]
        for f in ((try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? [])
        where f.pathExtension == "safetensors" && f.lastPathComponent.hasPrefix("model") {
            for (k, v) in try loadArrays(url: f) {
                if k.hasPrefix("vision_tower.") { raw[String(k.dropFirst("vision_tower.".count))] = v }
                else if k.hasPrefix("model.visual.") { raw[String(k.dropFirst("model.visual.".count))] = v }
            }
        }
        guard !raw.isEmpty else { throw SDXLError.unsupported("\(directory.lastPathComponent) has no vision encoder.") }
        var dense: [String: MLXArray] = [:]
        for (k, v) in raw where !k.hasSuffix(".scales") && !k.hasSuffix(".biases") {
            let base = k.hasSuffix(".weight") ? String(k.dropLast(7)) : k
            if k.hasSuffix(".weight"), let sc = raw[base + ".scales"] {
                dense[k] = dequantized(v, scales: sc, biases: raw[base + ".biases"], groupSize: groupSize, bits: bits, mode: mode)
                    .asType(.float32)
            } else {
                dense[k] = v
            }
        }
        // MLX conv layout [out, T, H, W, C] -> HF [out, C, T, H, W]
        if let pe = dense["patch_embed.proj.weight"], pe.ndim == 5, pe.dim(4) == 3 { dense["patch_embed.proj.weight"] = pe.transposed(0, 4, 1, 2, 3) }
        let v = try Qwen3VLVision(weights: dense)
        vision = v
        return v
    }

    /// SDMLX qwen21_prompt.format_prompt + mlx_vlm generate (Comfy sampling order). `images`: RGB [H, W, 3] in [0, 1].
    /// Returns the raw generated text.
    public func generate(prompt: String, systemPrompt: String, thinking: Bool, maxTokens: Int, sampling: TextSampling,
                         useTemplate: Bool, images: [MLXArray] = [], progress: (Int, Int) -> Bool) throws -> String {
        var text = prompt
        if !prompt.hasPrefix("<|im_start|>") {
            let media = String(repeating: "<|vision_start|><|image_pad|><|vision_end|>", count: images.count)
            text = chat(prompt: prompt, system: useTemplate ? systemPrompt : "", media: media, thinking: thinking)
        }
        let raw = tokenizer.encode(text)
        // image placeholders -> one token per merged patch, vision features spliced into the embeddings
        var visual: [(MLXArray, (Int, Int))] = []
        let visionStart = ProcessInfo.processInfo.systemUptime
        if raw.contains(imageToken) {
            let tower = try visionTower()
            visual = images.map { let r = tower.encode($0); return (r.0, r.2) }
        }
        if sampling.onVision != nil && !visual.isEmpty { eval(visual.map { $0.0 }) }
        let visionSeconds = visual.isEmpty ? 0 : ProcessInfo.processInfo.systemUptime - visionStart
        var ids: [Int32] = [], spans: [(start: Int, count: Int, gh: Int, gw: Int)] = []
        for tok in raw {
            if tok == imageToken, spans.count < visual.count {
                let (gh, gw) = visual[spans.count].1
                spans.append((ids.count, gh * gw / 4, gh, gw))
                ids += Array(repeating: tok, count: gh * gw / 4)
            } else { ids.append(tok) }
        }
        if spans.count != images.count { throw SDXLError.unsupported("Image placeholders in the prompt do not match the images.") }
        let l = ids.count
        sampling.onVision?(visionSeconds, spans.reduce(0) { $0 + $1.count }, l)
        var x = embed(ids)
        if !spans.isEmpty {
            var parts: [MLXArray] = [], cursor = 0
            for (sp, v) in zip(spans, visual) {
                if sp.start > cursor { parts.append(x[0..., cursor ..< sp.start]) }
                parts.append(v.0.asType(x.dtype).expandedDimensions(axis: 0))
                cursor = sp.start + sp.count
            }
            if cursor < l { parts.append(x[0..., cursor...]) }
            x = concatenated(parts, axis: 1)
        }
        // M-RoPE positions: image tokens (t, row, col) from the block start, text continues after the largest one
        var pos = [[Float]](repeating: (0 ..< l).map(Float.init), count: 3)
        var offset = 0
        for sp in spans {
            let end = sp.start + sp.count, maxLen = max(sp.gh, sp.gw) / 2, base = sp.start + offset
            for i in end ..< l { for a in 0 ..< 3 { pos[a][i] = Float(base + maxLen + (i - end)) } }
            let mw = sp.gw / 2
            for j in 0 ..< sp.count {
                pos[0][sp.start + j] = Float(base); pos[1][sp.start + j] = Float(base + j / mw); pos[2][sp.start + j] = Float(base + j % mw)
            }
            offset += maxLen - sp.count
        }
        var nextPos = (pos.map { $0.max() ?? -1 }.max() ?? -1) + 1
        var states = [LayerState](repeating: LayerState(), count: layers)
        var history = ids
        var out: [Int32] = []
        if ProcessInfo.processInfo.environment["QWEN35_DEBUG"] != nil {
            FileHandle.standardError.write(Data("qwen35: ids \(l) x \(x.shape) visual \(visual.map { ($0.0.shape, $0.1) }) spans \(spans.map { ($0.start, $0.count) })\n".utf8))
            eval(x); FileHandle.standardError.write(Data("qwen35: embeds ok\n".utf8))
        }
        let timing = ProcessInfo.processInfo.environment["QWEN35_TIMING"] != nil
        // keep MLX's buffer cache small while generating (freed step buffers would otherwise pile up)
        let previousCache = Memory.cacheLimit
        Memory.cacheLimit = 1 << 30
        defer { Memory.cacheLimit = previousCache; Memory.clearCache() }
        if let model = self as? Qwen4LM,
           let result = try model.generateWithMTP(x, ids: ids, positions: pos, start: nextPos, states: &states,
                                                  sampling: sampling, maxTokens: maxTokens, progress: progress) {
            return result
        }
        var tf = 0.0, th = 0.0, t0 = Date()
        var logits = forward(x, positions: pos, states: &states, tokens: ids)
        if timing { FileHandle.standardError.write(Data(String(format: "qwen35: prefill %d tokens %.2f s\n", l, Date().timeIntervalSince(t0)).utf8)) }
        defer { if timing { FileHandle.standardError.write(Data(String(format: "qwen35: decode forward %.2f s, host %.2f s, %d tokens\n", tf, th, out.count).utf8)) } }
        // pipelined like mlx_lm: the next step is queued on the GPU before the current token is read back
        MLXRandom.seed(sampling.seed)
        let vocab = logits.dim(0)
        let usePenalty = sampling.doSample && (sampling.repetitionPenalty != 1 || sampling.presencePenalty != 0)
        var seen: MLXArray? = nil
        if usePenalty {
            var m = [Bool](repeating: false, count: vocab)
            for id in history where Int(id) < vocab { m[Int(id)] = true }
            seen = MLXArray(m)
        }
        let positions = MLXArray(0 ..< vocab).asType(.int32)
        var y = sampleGPU(logits, sampling, seen: seen)
        asyncEval(y)
        for step in 0 ..< maxTokens {
            t0 = Date()
            if usePenalty { seen = seen! .|| (positions .== y) }
            let known: Int32? = needsTokens ? y.item(Int32.self) : nil
            if let known, stopIDs.contains(known) { break }
            var nextY: MLXArray? = nil
            if step + 1 < maxTokens {
                let next = forward(embed(y), positions: [[nextPos], [nextPos], [nextPos]], states: &states, tokens: known.map { [$0] } ?? [], lazy: true)
                nextY = sampleGPU(next, sampling, seen: seen)
                asyncEval(nextY!)
                nextPos += 1
            }
            tf += Date().timeIntervalSince(t0); t0 = Date()
            let token = known ?? y.item(Int32.self)
            th += Date().timeIntervalSince(t0)
            if stopIDs.contains(token) { break }
            out.append(token)
            history.append(token)
            if !progress(step + 1, maxTokens) { throw SDXLError.interrupted }
            guard let n = nextY else { break }
            y = n
        }
        return tokenizer.decode(out)
    }
}

/// Interleaved M-RoPE (Qwen3.5, mlx_vlm position selector) for positions [3][t]: cos/sin [t, ropeDim] FP32
func qwen35MRoPE(_ pos: [[Float]], ropeDim: Int, theta: Double, sections: [Int]) -> (MLXArray, MLXArray) {
    let half = ropeDim / 2, t = pos[0].count
    let inv = (0 ..< half).map { Float(1 / pow(theta, Double(2 * $0) / Double(ropeDim))) }
    var axis = [Int](repeating: 0, count: half)
    for (dim, offset) in [(1, 1), (2, 2)] {
        var idx = offset
        while idx < min(sections[dim] * 3, half) { axis[idx] = dim; idx += 3 }
    }
    var f = [Float](repeating: 0, count: t * half)
    for i in 0 ..< t { for d in 0 ..< half { f[i * half + d] = pos[axis[d]][i] * inv[d] } }
    let freqs = MLXArray(f, [t, half])
    let emb = concatenated([freqs, freqs], axis: -1)
    return (cos(emb), sin(emb))
}
