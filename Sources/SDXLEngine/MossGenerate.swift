// Text generation with the Qwen3.5-9B of MOSS Image (prompt enhancer, like ComfyUI's TextGenerate): prefill with
// state capture, then token by token with the Gated-DeltaNet recurrent/conv states and a KV cache for the
// full-attention layers.

import Foundation
import MLX

public struct TextSampling {
    /// Qwen 4 proposals per verification. Zero disables drafting. One is the automatic default.
    public var mtpDepth = 1
    public var onVision: ((Double, Int, Int) -> Void)?
    public var onMTP: ((_ depth: Int, _ accepted: Int, _ checked: Int) -> Void)?
    public var doSample = true
    public var temperature: Float = 0.7
    public var topK = 64
    public var topP: Float = 0.95
    public var minP: Float = 0.05
    public var repetitionPenalty: Float = 1.05
    public var presencePenalty: Float = 0
    public var seed: UInt64 = 0
    public init() {}
}

/// Text hidden states [1, T, 4096] and where the image tokens are
public struct MossGroundedText {
    public let hidden: MLXArray
    public let images: [Range<Int>]
}

extension MossTextEncoder {
    struct LayerState {
        var conv: MLXArray?  // last 3 pre-conv inputs [b, 3, C]
        var rec: MLXArray?  // [b, Hv, Dv, Dk]
        var k: MLXArray?, v: MLXArray?  // [b, kvHeads, T, D]
    }

    func embed(_ ids: [Int32]) -> MLXArray {
        let t = ids.count, idArr = MLXArray(ids)
        let emb = w["embed_tokens.weight"]!
        if emb.dtype == .int8 {
            let sc = w["embed_tokens.weight_scale"]!.asType(.float32)
            var rows = emb.take(idArr, axis: 0).asType(.float32) * (sc.ndim == 0 ? sc : sc.take(idArr, axis: 0))
            rows = matmul(rows.reshaped(t, hidden / 256, 256), hadamardMatrix(256).T).reshaped(t, hidden)
            return rows.asType(.bfloat16).asType(.float32).reshaped(1, t, hidden)
        }
        return emb.take(idArr, axis: 0).asType(.bfloat16).asType(.float32).reshaped(1, t, hidden)
    }

    func ropeAt(_ start: Int, _ t: Int) -> (MLXArray, MLXArray) {
        let half = ropeDim / 2
        let inv = (0 ..< half).map { Float(1 / pow(ropeTheta, Double(2 * $0) / Double(ropeDim))) }
        let pos = MLXArray(start ..< start + t).asType(.float32).reshaped(t, 1)
        let freqs = pos * MLXArray(inv).reshaped(1, half)
        let e = concatenated([freqs, freqs], axis: -1)
        return (cos(e), sin(e))
    }

    func attentionStep(_ x: MLXArray, _ p: String, start: Int, state: inout LayerState) -> MLXArray {
        let b = x.dim(0), t = x.dim(1)
        let (c, s) = ropeOverride ?? ropeAt(start, t)
        let qg = lin(p + "self_attn.q_proj")(x).reshaped(b, t, heads, 2 * headDim).split(parts: 2, axis: -1)
        let gate = qg[1].reshaped(b, t, -1)
        let q = applyRope(norm(qg[0], p + "self_attn.q_norm.weight").transposed(0, 2, 1, 3), cos: c, sin: s)
        var k = applyRope(norm(lin(p + "self_attn.k_proj")(x).reshaped(b, t, kvHeads, headDim), p + "self_attn.k_norm.weight")
            .transposed(0, 2, 1, 3), cos: c, sin: s)
        var v = lin(p + "self_attn.v_proj")(x).reshaped(b, t, kvHeads, headDim).transposed(0, 2, 1, 3)
        if let pk = state.k, let pv = state.v { k = concatenated([pk, k], axis: 2); v = concatenated([pv, v], axis: 2) }
        state.k = k; state.v = v
        let total = k.dim(2)
        var mask: MLXArray? = nil
        if t > 1 {
            // causal within the new tokens, everything before is visible
            let qi = MLXArray(total - t ..< total).reshaped(t, 1), ki = MLXArray(0 ..< total).reshaped(1, total)
            mask = which(ki .> qi, MLXArray(-Float.greatestFiniteMagnitude / 4), MLXArray(Float(0))).reshaped(1, 1, t, total)
        }
        let kk = repeated(k, count: heads / kvHeads, axis: 1), vv = repeated(v, count: heads / kvHeads, axis: 1)
        var scores = matmul(q, kk.swappedAxes(-1, -2)) * Float(1 / Double(headDim).squareRoot())
        if let mask { scores = scores + mask }
        let out = matmul(softmax(scores, axis: -1), vv).transposed(0, 2, 1, 3).reshaped(b, t, -1)
        return lin(p + "self_attn.o_proj")(out * (1 / (1 + exp(-gate))))
    }

    func deltaNetStep(_ x: MLXArray, _ p: String, state: inout LayerState) -> MLXArray {
        let b = x.dim(0), t = x.dim(1)
        let keyDim = lHeadsK * lHeadK, valueDim = lHeadsV * lHeadV, convDim = 2 * keyDim + valueDim
        let mixed = lin(p + "linear_attn.in_proj_qkv")(x)
        let z = lin(p + "linear_attn.in_proj_z")(x).reshaped(b, t, lHeadsV, lHeadV)
        let bGate = lin(p + "linear_attn.in_proj_b")(x)
        let aGate = lin(p + "linear_attn.in_proj_a")(x)
        let kw = w[p + "linear_attn.conv1d.weight"]!.asType(.bfloat16).asType(.float32).reshaped(convDim, -1)
        let ks = kw.dim(1)
        let history = state.conv ?? MLXArray.zeros([b, ks - 1, convDim])
        let padded = concatenated([history, mixed], axis: 1)
        state.conv = padded[0..., (padded.dim(1) - (ks - 1))...]
        var conv = MLXArray.zeros([b, t, convDim])
        for j in 0 ..< ks { conv = conv + padded[0..., j ..< j + t, 0...] * kw[0..., j].reshaped(1, 1, convDim) }
        conv = conv / (1 + exp(-conv))
        let parts = conv.split(indices: [keyDim, 2 * keyDim], axis: -1)
        func l2(_ v: MLXArray) -> MLXArray { v / maximum(sqrt((v * v).sum(axis: -1, keepDims: true)), 1e-12) }
        var q = l2(parts[0].reshaped(b, t, lHeadsK, lHeadK)) * Float(1 / Double(lHeadK).squareRoot())
        var k = l2(parts[1].reshaped(b, t, lHeadsK, lHeadK))
        let v = parts[2].reshaped(b, t, lHeadsV, lHeadV)
        let rep = lHeadsV / lHeadsK
        q = repeated(q, count: rep, axis: 2); k = repeated(k, count: rep, axis: 2)
        let aLog = w[p + "linear_attn.A_log"]!.asType(.bfloat16).asType(.float32)
        let dtBias = w[p + "linear_attn.dt_bias"]!.asType(.bfloat16).asType(.float32)
        let decay = exp(-exp(aLog) * log1p(exp(aGate + dtBias)))
        let beta = 1 / (1 + exp(-bGate))
        var rec = state.rec ?? MLXArray.zeros([b, lHeadsV, lHeadV, lHeadK])
        var outs: [MLXArray] = []
        for i in 0 ..< t {
            let qi = q[0..., i], ki = k[0..., i], vi = v[0..., i]
            rec = rec * decay[0..., i].reshaped(b, lHeadsV, 1, 1)
            let kvMem = matmul(rec, ki.expandedDimensions(axis: -1)).squeezed(axis: -1)
            let delta = (vi - kvMem) * beta[0..., i].reshaped(b, lHeadsV, 1)
            rec = rec + delta.expandedDimensions(axis: -1) * ki.expandedDimensions(axis: -2)
            outs.append(matmul(rec, qi.expandedDimensions(axis: -1)).squeezed(axis: -1))
            if i % 16 == 15 { eval(rec) }
        }
        state.rec = rec
        let o = stacked(outs, axis: 1)
        let g = w[p + "linear_attn.norm.weight"]!.asType(.bfloat16).asType(.float32)
        let gated = MLXFast.rmsNorm(o, weight: g, eps: 1e-6) * (z / (1 + exp(-z)))
        return lin(p + "linear_attn.out_proj")(gated.reshaped(b, t, -1))
    }

    /// Runs tokens through all layers with the states; returns next-token logits [vocab] (FP32).
    func forwardLogits(_ ids: [Int32], start: Int, states: inout [LayerState]) -> MLXArray {
        forwardEmbeds(embed(ids), start: start, states: &states)
    }

    func forwardEmbeds(_ input: MLXArray, start: Int, states: inout [LayerState]) -> MLXArray {
        var x = input
        for i in 0 ..< layers {
            let p = "layers.\(i)."
            let h = norm(x, p + "input_layernorm.weight")
            x = x + ((i % 4 == 3) ? attentionStep(h, p, start: start, state: &states[i]) : deltaNetStep(h, p, state: &states[i]))
            let y = norm(x, p + "post_attention_layernorm.weight")
            let g = lin(p + "mlp.gate_proj")(y), u = lin(p + "mlp.up_proj")(y)
            x = x + lin(p + "mlp.down_proj")((g / (1 + exp(-g))) * u)
            eval(x)
        }
        let last = norm(x[0..., (x.dim(1) - 1)...], "norm.weight")
        let logits = lin("lm_head")(last).reshaped(-1).asType(.float32)
        eval(logits)
        return logits
    }

    /// The vision tower stored in the same file ("model.visual.", int8 Comfy layers kept quantized)
    func visionTower() throws -> Qwen3VLVision {
        if let v = visionBox.v { return v }
        var dense: [String: MLXArray] = [:]
        for (k, v) in try loadComfyArrays(weightsURL) where k.hasPrefix("model.visual.") { dense[String(k.dropFirst("model.visual.".count))] = v }
        guard !dense.isEmpty else { throw SDXLError.unsupported("This MOSS text encoder has no vision encoder.") }
        // int8 Comfy layers -> dense FP32: W = q·scale (rows), with ConvRot W_eff = W·Hᵀ blockwise (y = (x·H)·Wᵀ)
        for k in Array(dense.keys) where k.hasSuffix(".weight") && dense[k]!.dtype == .int8 {
            let base = String(k.dropLast(7))
            guard let scale = dense[base + ".weight_scale"] else { continue }
            var wq = dense[k]!.asType(.float32) * scale.asType(.float32).reshaped(-1, 1)
            let desc = dense[base + ".comfy_quant"].map { String(decoding: $0.asArray(UInt8.self), as: UTF8.self) } ?? ""
            if desc.contains("\"convrot\": true") || desc.contains("\"convrot\":true") {
                var size = 256
                if let r = desc.range(of: #"convrot_groupsize"\s*:\s*(\d+)"#, options: .regularExpression) {
                    size = Int(desc[r].split(separator: ":").last!.trimmingCharacters(in: .whitespaces)) ?? 256
                }
                let n = wq.dim(0), kk = wq.dim(1)
                wq = matmul(wq.reshaped(n, kk / size, size), hadamardMatrix(size).T).reshaped(n, kk)
            }
            dense[k] = wq
        }
        for k in Array(dense.keys) where k.hasSuffix(".comfy_quant") || k.hasSuffix(".weight_scale") { dense[k] = nil }
        let v = try Qwen3VLVision(weights: dense)
        visionBox.v = v
        return v
    }

    /// Tokens and embeddings of a full chat text whose <|image_pad|> markers stand for `images` (RGB [H, W, 3] in [0, 1]),
    /// with the M-RoPE tables (nil without images), the position after the prompt and the token range of each image.
    func grounded(_ text: String, images: [MLXArray]) throws
        -> (ids: [Int32], embeds: MLXArray, positions: (MLXArray, MLXArray)?, nextPosition: Int, images: [Range<Int>]) {
        let raw = tokenizer.encode(text)
        let imageToken = tokenizer.token("<|image_pad|>") ?? 248056
        var visual: [(MLXArray, (Int, Int))] = []
        if !images.isEmpty {
            let tower = try visionTower()
            visual = images.map { let r = tower.encode($0); return (r.0, r.2) }
        }
        var ids: [Int32] = [], spans: [(start: Int, count: Int, gh: Int, gw: Int)] = []
        for tok in raw {
            if tok == imageToken, spans.count < visual.count {
                let (gh, gw) = visual[spans.count].1
                spans.append((ids.count, gh * gw / 4, gh, gw))
                ids += Array(repeating: tok, count: gh * gw / 4)
            } else { ids.append(tok) }
        }
        let l = ids.count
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
        let next = Int((pos.map { $0.max() ?? -1 }.max() ?? -1) + 1)
        return (ids, x, spans.isEmpty ? nil : qwen35MRoPE(pos, ropeDim: ropeDim, theta: ropeTheta, sections: [11, 11, 10]), next,
                spans.map { $0.start ..< $0.start + $0.count })
    }

    /// Hidden states of a prompt with images (MOSS caption template, like `encode(_:)`).
    public func encodeGrounded(_ prompt: String, images: [MLXArray]) throws -> MossGroundedText {
        let input = try grounded(template(prompt), images: images)
        let h = encode(embeds: input.embeds, positions: input.positions)
        eval(h)
        return MossGroundedText(hidden: h, images: input.images)
    }

    public var canGenerate: Bool { w["lm_head.weight"] != nil || linears["lm_head"] != nil }

    /// ComfyUI TextGenerate for this model: chat template (optional system prompt, thinking block), sampling like
    /// comfy/text_encoders/llama.py (penalties, temperature, top-k, min-p, top-p). Returns the decoded text.
    public func generate(prompt: String, systemPrompt: String = "", thinking: Bool, maxTokens: Int, sampling: TextSampling,
                         useTemplate: Bool = true, images: [MLXArray] = [], progress: (Int, Int) -> Bool) throws -> String {
        guard canGenerate else { throw SDXLError.unsupported("This text encoder has no language head (lm_head) for generation.") }
        // SDMLX moss_prompt.enhance: the MOSS prompt-enhancer system prompt unless one is connected
        var text = prompt
        if !prompt.hasPrefix("<|im_start|>") {
            let system = useTemplate && systemPrompt.isEmpty ? mossPromptEnhancerSystem : systemPrompt
            let prefix = useTemplate ? "<|im_start|>system\n\(system)<|im_end|>\n" : ""
            let media = String(repeating: "<|vision_start|><|image_pad|><|vision_end|>", count: images.count)
            text = prefix + "<|im_start|>user\n\(media)\(prompt)<|im_end|>\n<|im_start|>assistant\n" + (thinking ? "<think>\n" : "<think>\n\n</think>\n\n")
        }
        let input = try grounded(text, images: images)
        let (ids, x) = (input.ids, input.embeds)
        var nextPos = input.nextPosition
        let stops = Set(["<|im_end|>", "<|endoftext|>"].compactMap { tokenizer.token($0) })
        var states = [LayerState](repeating: LayerState(), count: layers)
        var rng = SplitMix64(seed: sampling.seed)
        var seen = Set(ids)
        var out: [Int32] = []
        ropeOverride = input.positions
        var logits = forwardEmbeds(x, start: 0, states: &states)
        ropeOverride = nil
        for step in 0 ..< maxTokens {
            var lg = logits.asArray(Float.self)
            if sampling.repetitionPenalty != 1 || sampling.presencePenalty != 0 {
                for id in seen where Int(id) < lg.count {
                    var v = lg[Int(id)]
                    if sampling.repetitionPenalty != 1 { v = v < 0 ? v * sampling.repetitionPenalty : v / sampling.repetitionPenalty }
                    lg[Int(id)] = v - sampling.presencePenalty
                }
            }
            let next = sampling.doSample && sampling.temperature > 0 ? Self.sample(lg, sampling, &rng) : Int32(lg.indices.max { lg[$0] < lg[$1] }!)
            out.append(next)
            seen.insert(next)
            if stops.contains(next) { break }
            if !progress(step + 1, maxTokens) { throw SDXLError.interrupted }
            logits = forwardLogits([next], start: nextPos, states: &states)
            nextPos += 1
        }
        if let last = out.last, stops.contains(last) { out.removeLast() }
        return tokenizer.decode(out)
    }

    static func sample(_ logitsIn: [Float], _ s: TextSampling, _ rng: inout SplitMix64) -> Int32 {
        let scaled = logitsIn.map { $0 / s.temperature }
        let idx = TextCandidates.ranked(scaled, topK: s.topK)
        var vals = idx.map { scaled[$0] }
        func softmax(_ v: [Float]) -> [Float] {
            let m = v.max() ?? 0
            let e = v.map { exp($0 - m) }
            let sum = e.reduce(0, +)
            return e.map { $0 / sum }
        }
        if s.minP > 0 {
            let p = softmax(vals), top = p.max() ?? 0
            for i in vals.indices where p[i] < s.minP * top { vals[i] = -.greatestFiniteMagnitude }
        }
        if s.topP < 1 {
            let p = softmax(vals)  // vals are sorted descending
            var cum: Float = 0
            for i in vals.indices {
                if i > 0 && cum >= s.topP { vals[i] = -.greatestFiniteMagnitude }
                cum += p[i]
            }
        }
        let logits = softmax(vals)
        var r = Float(rng.nextDouble())
        for i in logits.indices {
            r -= logits[i]
            if r <= 0 { return Int32(idx[i]) }
        }
        return Int32(idx[0])
    }
}

struct SplitMix64 {
    var state: UInt64
    init(seed: UInt64) { state = seed &+ 0x9E37_79B9_7F4A_7C15 }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func nextDouble() -> Double { Double(next() >> 11) / Double(1 << 53) }
}
