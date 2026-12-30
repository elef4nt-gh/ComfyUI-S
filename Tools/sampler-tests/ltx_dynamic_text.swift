// CPU regression check for LTX prompt length, positions, registers and ArcFace.
// A tiny six-layer Gemma exercises both local and global attention.
import Foundation
import MLX
import SDXLEngine

try Device.withDefaultDevice(.cpu) {
    let dir = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    let vocab = #"{"model":{"vocab":{"<bos>":2,"<pad>":0,"a":4,"b":5},"merges":[]}}"#
    try Data(vocab.utf8).write(to: dir.appending(path: "tokenizer.json"))
    let hidden = 32, depth = 6, dim = 64
    var seed: UInt64 = 123
    func weight(_ shape: [Int]) -> MLXArray {
        let data = (0..<shape.reduce(1, *)).map { _ -> Float in
            seed = seed &* 6364136223846793005 &+ 1
            return (Float(seed >> 40) / 16777216 - 0.5) * 0.25
        }
        return MLXArray(data, shape).asType(.bfloat16)
    }
    var weights: [String: MLXArray] = [:]
    let base = "language_model.model."
    weights[base + "embed_tokens.weight"] = weight([6, hidden])
    for i in 0..<depth {
        let p = base + "layers.\(i)."
        for k in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
            weights[p + k + ".weight"] = weight([hidden])
        }
        for k in ["q_norm", "k_norm"] { weights[p + "self_attn." + k + ".weight"] = weight([256]) }
        for k in ["q_proj", "k_proj", "v_proj"] { weights[p + "self_attn." + k + ".weight"] = weight([256, hidden]) }
        weights[p + "self_attn.o_proj.weight"] = weight([hidden, 256])
        for k in ["gate_proj", "up_proj", "down_proj"] { weights[p + "mlp." + k + ".weight"] = weight([hidden, hidden]) }
    }
    // Split each layer across files and exercise the embedding row reader.
    func firstShard(_ key: String) -> Bool { key.contains("embed_tokens") || key.hasSuffix(".k_proj.weight") }
    try save(arrays: weights.filter { firstShard($0.key) }, url: dir.appending(path: "embedding.safetensors"))
    try save(arrays: weights.filter { !firstShard($0.key) }, url: dir.appending(path: "weights.safetensors"))
    var connector: [String: MLXArray] = [:]
    for k in ["audio", "video"] {
        connector["text_embedding_projection.\(k)_aggregate_embed.weight"] = weight([dim, hidden * (depth + 1)])
        connector["\(k)_embeddings_connector.learnable_registers"] = weight([32, dim])
    }
    let file = dir.appending(path: "connector.safetensors")
    try save(arrays: connector, url: file)
    let te = try LTX2TextEncoder(gemmaDir: dir, connector: file)
    let gemma = try Gemma3Text(dir: dir)
    let full = try LTX2Connector(url: file)
    for count in [1, 52, 256, 257, 512, 513, 768, 769, 1024, 1025] {
        let prompt = String(String(repeating: "ab", count: count).prefix(count - 1))
        let valid = min(count, 1024)
        let ids = (Array(repeating: Int32(0), count: 1024 - valid) + [2] + prompt.map { Int32($0 == "a" ? 4 : 5) })
        let mask = (0..<1024).map { $0 >= 1024 - valid }
        let fixed = try gemma.allHiddenStates(Array(ids.suffix(1024)), valid: mask)
        let extra = (count == 257 || count == 1024) ? weight([1, 3, 2 * dim]) : nil
        let expected = full(fixed, valid: valid, extraTokens: extra)
        let got = try te.encode(prompt, extraTokens: extra)
        for (lhs, rhs) in [(got.0, expected.0), (got.1, expected.1)] {
            precondition(lhs.shape == [1, count == 1024 ? 1056 : 1024, dim])
            let error = abs(lhs - rhs).max().item(Float.self)
            print("tokens", count, "max error", error)
            precondition(error == 0)
        }
    }

    // Replacing a tokenizer in place must also invalidate cached conditioning.
    let model = try LTX2Model(package: dir, gemmaDir: dir)
    func prepare(_ automatic: Bool, available: Int = 44_000_000_000) throws {
        try model.prepareReuse(automatic: automatic, available: available, width: 384, height: 256, frames: 9)
    }
    try prepare(true)
    let before = try model.encode("aa")
    let normal = try te.encode("aa")
    precondition(abs(normal.0 - before.0).max().item(Float.self) == 0)
    precondition(abs(normal.1 - before.1).max().item(Float.self) == 0)
    if ProcessInfo.processInfo.physicalMemory >= 64 << 30 {
        precondition(model.streamsGemma && model.retainedTextBytes > 0)
    }
    try prepare(true)
    let hit = try model.encode("aa")
    precondition(before.0 === hit.0 && before.1 === hit.1)
    let target = try model.encode("bb")
    precondition(abs(before.0 - target.0).max().item(Float.self) > 0)
    let swapped = vocab.replacingOccurrences(of: #""a":4,"b":5"#, with: #""a":5,"b":4"#)
    try Data(swapped.utf8).write(to: dir.appending(path: "tokenizer.json"), options: .atomic)
    let after = try model.encode("aa")
    precondition(abs(target.0 - after.0).max().item(Float.self) == 0)
    precondition(abs(target.1 - after.1).max().item(Float.self) == 0)
    try model.prepareReuse(automatic: true, available: 44_000_000_000, width: 704, height: 1280, frames: 169)
    precondition(model.streamsGemma == (ProcessInfo.processInfo.physicalMemory >= 64 << 30))
    try model.prepareReuse(automatic: true, available: 42_000_000_000, width: 704, height: 1280, frames: 169)
    precondition(!model.streamsGemma)
    try prepare(false)
    precondition(!model.streamsGemma)
    precondition(model.retainedTextBytes == 0 && !model.hasTransformer)
    let stillCached = try model.encode("aa")
    precondition(after.0 === stillCached.0)
    try prepare(true)
    _ = try model.encode("ab")
    try prepare(true, available: 12_000_000_000)
    precondition(model.retainedTextBytes == 0)
    try prepare(true)
    let original = try model.encode("ba")
    let replacement = dir.appending(path: "replacement.safetensors")
    try save(arrays: connector, url: replacement)
    _ = try FileManager.default.replaceItemAt(file, withItemAt: replacement)
    try prepare(true)
    precondition(model.retainedTextBytes == 0)
    let refreshed = try model.encode("ba")
    precondition(original.0 !== refreshed.0)
    precondition(abs(original.0 - refreshed.0).max().item(Float.self) == 0)
    // After more than four distinct prompts, changing only a seed should
    // still reuse both the latest positive and the common negative prompt.
    for i in 1...10 {
        let common = try model.encode("ba")
        precondition(common.0 === refreshed.0)
        let prompt = String(repeating: "a", count: i)
        let positive = try model.encode(prompt)
        let newSeed = try model.encode(prompt)
        precondition(newSeed.0 === positive.0 && newSeed.1 === positive.1)
    }
    model.releaseWeights()
    precondition(model.retainedTextBytes == 0)
    print("Prompt and weight reuse, Low Memory, pressure, tokenizer and connector replacement passed")
}

// Optional GPU regression. Small CPU tensors do not exercise Metal's
// shape-dependent rounding. Load one set of Gemma weights at a time.
if CommandLine.arguments.count == 3 {
    let dir = URL(fileURLWithPath: CommandLine.arguments[1])
    let checkpoint = URL(fileURLWithPath: CommandLine.arguments[2])
    let tokenizer = try GemmaTokenizer(url: dir.appending(path: "tokenizer.json"))
    let scene = "A red fox with thick winter fur trots through powdery snow in a quiet pine forest. The camera tracks it from the side in a medium shot, tiny snowflakes catch the warm sunlight. Realistic nature documentary. Soft crunching footsteps in snow, faint birdsong."
    let prompts = [1, 6, 11].map { Array(repeating: scene, count: $0).joined(separator: " ") }
    func reference() throws -> [(MLXArray, MLXArray)] {
        let gemma = try Gemma3Text(dir: dir)
        let connector = try LTX2Connector(url: checkpoint)
        return try prompts.map { prompt in
            let ids = tokenizer.encode(prompt)
            let padded = Array(repeating: tokenizer.pad, count: 1024 - ids.count) + ids
            let states = try gemma.allHiddenStates(padded, valid: padded.indices.map { $0 >= 1024 - ids.count })
            let pair = connector(states, valid: ids.count)
            eval(pair.0, pair.1)
            return pair
        }
    }
    let baseline = try reference()
    Memory.clearCache()
    let encoder = try LTX2TextEncoder(gemmaDir: dir, connector: checkpoint, tokenizer: tokenizer)
    for (prompt, expected) in zip(prompts, baseline) {
        let got = try encoder.encode(prompt)
        let video = abs(got.0 - expected.0).max().item(Float.self)
        let audio = abs(got.1 - expected.1).max().item(Float.self)
        print("GPU tokens", tokenizer.encode(prompt).count, "video max error", video, "audio max error", audio)
        precondition(video == 0 && audio == 0)
    }
}
