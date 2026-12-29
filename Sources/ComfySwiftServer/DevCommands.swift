// Development and diagnostic CLI commands (extracted from main.swift).

import Foundation
import MLX
import MLXRandom
import SDXLEngine

func runDevCommandIfRequested(args: [String: String], env: Environment) throws {
    if let ckpt = args["compare-checkpoint"], let pkg = args["package"] {
        print(try compareCheckpoint(URL(fileURLWithPath: ckpt), package: URL(fileURLWithPath: pkg)))
        exit(0)
    }
    if let path = args["dump-cond"], let promptsFile = args["prompts"], let outDir = args["out"] {
        // Development: write context/pooled for each prompt as raw float32 (for comparison with ComfyUI)
        let m = try SDXLModel(packageURL: URL(fileURLWithPath: path), configDir: env.configDir)
        let prompts = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: promptsFile))) as! [String]
        for (i, p) in prompts.enumerated() {
            let c = try m.encode(p)
            for (name, a) in [("ctx", c.context), ("pooled", c.pooled)] {
                let f = a.asType(.float32)
                try Data(f.asArray(Float.self).withUnsafeBufferPointer { Data(buffer: $0) })
                    .write(to: URL(fileURLWithPath: outDir).appending(path: "\(i)_\(name)_\(f.shape.map(String.init).joined(separator: "x")).f32"))
            }
        }
        exit(0)
    }
    if let w = args["moss-text-test"], let tok = args["tokenizer"], let ref = args["ref"] {
        print(try MossDebug.runText(weights: URL(fileURLWithPath: w), tokenizer: URL(fileURLWithPath: tok), ref: URL(fileURLWithPath: ref), prompt: "a red fox sitting in a snowy forest, photo"))
        exit(0)
    }
    if let ref = args["sdxl-adapter-test"], let pkg = args["package"], let m = args["adapter-models"] {
        // Development: ControlNet / IP-Adapter / FaceID / LoRA schedule against the Suite (Tools/sdxl-adapter-tests), CPU only
        print(try AdapterDebug.run(ref: URL(fileURLWithPath: ref), package: URL(fileURLWithPath: pkg), configs: env.configDir, models: URL(fileURLWithPath: m)))
        exit(0)
    }
    if let dir = args["flow-control-test"] {
        // Development: Fun ControlNets, Krea 2 control and MOSS edit/control against ComfyUI (Tools/flow-control-tests), CPU only
        try FlowControlDebug.run(folder: URL(fileURLWithPath: dir))
        exit(0)
    }
    if let cases = args["krea2edit-positions"] {
        // Development: reference positions for Tools/krea2edit-tests/positions.py; cases = JSON [[target h, w], [[h, w], …], centred, last, first]
        let list = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: cases))) as! [[Any]]
        let out = list.map { c -> [[Float]] in
            let t = c[0] as! [Int], grids = c[1] as! [[Int]]
            var r = Krea2References(latents: [], mode: .identity)
            r.centered = c[2] as! Bool
            r.placement = .init(rawValue: c[3] as! String)!; r.placementA = .init(rawValue: c[4] as! String)!
            return r.positions(grids: grids.map { ($0[0], $0[1]) }, targetGrid: (t[0], t[1]))
        }
        print(String(decoding: try JSONSerialization.data(withJSONObject: out), as: UTF8.self))
        exit(0)
    }
    if let img = args["vae-roundtrip"] {
        let (images, _) = try SDXLImages.load(url: URL(fileURLWithPath: img))
        for vaeName in (args["vaes"] ?? "").split(separator: ",").map(String.init) {
            let v = try StandaloneFlowVAE.load(env.vaeDir.appending(path: vaeName))
            let t0 = Date()
            let z = try v.encodeImages(images)
            let back = try v.decodeLatent(z, tileAbovePixels: .max)
            let a = back.pixels.asType(.float32)
            let w = back.width, h = back.height
            let x0 = (images.width - w) / 2, y0 = (images.height - h) / 2
            let b = images.pixels[0..., y0 ..< y0 + h, x0 ..< x0 + w].asType(.float32)
            let mse = ((a - b) * (a - b)).mean().item(Float.self)
            print(String(format: "%@ (%@): Latent %@, PSNR %.1f dB, %.1f s", vaeName, v.family, "\(z.shape)", 10 * log10(255 * 255 / mse),
                         Date().timeIntervalSince(t0)))
            if let out = args["save"] { try PNGWriter.png(back, index: 0, text: [:]).write(to: URL(fileURLWithPath: out + "_" + v.family + ".png")) }
            if v.family == "qwen21", let ref = args["qwen-ref"] {
                let r = try loadArrays(url: URL(fileURLWithPath: ref))["latent"]!
                let d = abs(z - r)
                print("  vs. SDMLX: relative mean", (d.mean() / abs(r).mean()).item(Float.self))
            }
        }
        exit(0)
    }
    if let path = args["krea2-memory"] {
        // Development: memory peaks of loading, one pass and VAE decode; CPU unless --gpu 1
        try MemoryDebug.krea2(URL(fileURLWithPath: path), vae: args["vae"].map { URL(fileURLWithPath: $0) }, size: args["size"].flatMap(Int.init),
                              gpu: args["gpu"] == "1", cacheGB: args["cache-gb"].flatMap(Double.init))
        exit(0)
    }
    if let path = args["quant-compare"], let other = args["against"], let layers = args["layers"] {
        // Development: the same layers from two files (int8 ConvRot / FP8) after loading, CPU only
        try QuantCompareDebug.run(URL(fileURLWithPath: path), against: URL(fileURLWithPath: other), layers: layers.split(separator: ",").map(String.init))
        exit(0)
    }
    if let path = args["int8-test"] {
        let arrays = try loadComfyArrays(URL(fileURLWithPath: path))
        let base = args["key"] ?? "model.language_model.layers.0.linear_attn.in_proj_qkv"
        let q = arrays[base + ".weight"]!, sc = arrays[base + ".weight_scale"]!
        let desc = String(decoding: arrays[base + ".comfy_quant"]!.asArray(UInt8.self), as: UTF8.self)
        let w = StoredWeight.comfyInt8(q, scale: sc, descriptor: desc)
        // reference: dense reconstruction like SDMLX inverse_convrot (W·Hᵀ blockwise)
        var dense = q.asType(.float32) * sc.asType(.float32).reshaped(-1, 1)
        let size = desc.contains("\"convrot_groupsize\": 64") ? 64 : 256
        let h = hadamardMatrix(size)
        dense = matmul(dense.reshaped(-1, dense.dim(1) / size, size), h.T).reshaped(dense.shape)
        let x = MLXRandom.normal([4, q.dim(1)])
        let y = w.linear(x), yr = matmul(x, dense.T)
        print(desc, "Linear rel.", (abs(y - yr).mean() / abs(yr).mean()).item(Float.self),
              "dense max", abs(w.dense(.float32) - dense).max().item(Float.self))
        exit(0)
    }
    if let f = args["taesd-test"], let input = args["latent"] {
        // TAESD decoder against ComfyUI: latent "latent" [1, C, h, w] (safetensors) -> "rgb" uint8 [H, W, 3] in --out
        let u = URL(fileURLWithPath: f)
        let x = try loadArrays(url: URL(fileURLWithPath: input))["latent"]!
        if u.lastPathComponent.contains("taeltx") {
            // LTX test data is [T,h,w,128], one output frame per latent.
            let rgb = try TAEHVDecoder(url: u, ltx: true).decodeFrames(x)
            try save(arrays: ["rgb": rgb], url: URL(fileURLWithPath: args["out"] ?? "taesd-test.safetensors"))
            print("TAELTX", x.shape, "->", rgb.shape)
            exit(0)
        }
        let d: PreviewDecoder = u.lastPathComponent.contains("taew") ? try TAEHVDecoder(url: u) : try TAESDDecoder(url: u)
        let rgb = d.decode(x.transposed(0, 2, 3, 1))
        try save(arrays: ["rgb": rgb], url: URL(fileURLWithPath: args["out"] ?? "taesd-test.safetensors"))
        print("TAESD", d.inputChannels, "channels", x.shape, "->", rgb.shape)
        exit(0)
    }
    if args["int8-gpu-test"] != nil {
        // Int8 on the GPU's neural accelerators against the regular 8-bit path and BF16: deviation and time per matmul
        guard Int8GPU.supported else { print("GPU Int8 requires M5 or later and macOS 26.2."); exit(1) }
        for (m, n, k) in [(33, 200, 320), (1000, 1000, 1056), (4096, 4096, 4096), (4352, 12288, 3072), (4352, 3072, 12288)] {
            let dense = MLXRandom.normal([n, k]) * 0.02
            let scale = abs(dense).max(axis: 1, keepDims: true) / 127
            let q = round(dense / scale).asType(.int8)
            let x = MLXRandom.normal([m, k]).asType(.bfloat16)
            let rotated = k % 256 == 0 ? "{\"convrot\":true}" : ""
            let regular = StoredWeight.comfyInt8(q, scale: scale, descriptor: rotated), fast = StoredWeight.comfyInt8(q, scale: scale, descriptor: rotated, int8GPU: true)
            let bf16 = StoredWeight.dense(dense.asType(.bfloat16))
            let exact = matmul(x.asType(.float32), regular.dense(.float32).T)
            regular.evaluate(); fast.evaluate(); bf16.evaluate(); eval(x, exact)
            func ms(_ w: StoredWeight) -> Double {
                for _ in 0 ..< 3 { eval(w.linear(x)) }
                let t0 = Date()
                for _ in 0 ..< 20 { eval(w.linear(x)) }
                return Date().timeIntervalSince(t0) * 50
            }
            func error(_ w: StoredWeight) -> Float { (abs(w.linear(x).asType(.float32) - exact).mean() / abs(exact).mean()).item(Float.self) * 100 }
            print(String(format: "%d × %d × %d: BF16 %.2f ms, MLX 8 Bit %.2f ms (%.2f %%), Int8-GPU %.2f ms (%.2f %%)", m, n, k,
                         ms(bf16), ms(regular), error(regular), ms(fast), error(fast)))
        }
        exit(0)
    }
    if let path = args["flux-vae-bench"] {
        let vae = try FluxVAE(url: URL(fileURLWithPath: path))
        Memory.cacheLimit = Int((Double(args["cache-gb"] ?? "0") ?? 0) * 1e9)
        let lat = MLXRandom.normal([1, 16, 128, 128]) * 0.5
        eval(lat)
        for tiled in [false, true] {
            Memory.clearCache()
            let base = Memory.activeMemory
            Memory.peakMemory = 0
            let t0 = Date()
            _ = vae.decode(lat, tileAbovePixels: tiled ? 0 : .max)
            print(String(format: "FLUX VAE 1024² %@: %.2f s, peak above baseline %.1f GB", tiled ? "tiled" : "untiled", Date().timeIntervalSince(t0),
                         Double(Memory.peakMemory - base) / 1e9))
        }
        exit(0)
    }
    if let dir = args["prompt-model-loss"] {
        print(try MossDebug.runPromptModelLoss(directory: URL(fileURLWithPath: dir), text: args["text"] ?? "The quick brown fox jumps over the lazy dog."))
        exit(0)
    }
    if let te = args["moss-generate"] {
        let enc = try MossTextEncoder(weights: URL(fileURLWithPath: te), tokenizerJSON: env.mossTokenizer)
        var sm = TextSampling()
        sm.doSample = args["greedy"] == nil
        let t0 = Date()
        var n = 0
        let text = try enc.generate(prompt: args["prompt"] ?? "a fox in the snow",
                                    systemPrompt: args["system"] ?? "You turn a short image request into one detailed English paragraph describing the finished image. Reply with the paragraph only.",
                                    thinking: false, maxTokens: Int(args["max"] ?? "200") ?? 200, sampling: sm) { i, _ in n = i; return true }
        let secs = Date().timeIntervalSince(t0)
        print(String(format: "%d Tokens in %.1f s (%.1f Tokens/s)", n, secs, Double(n) / secs))
        print(text)
        exit(0)
    }
    if let a = args["te-compare"], let b = args["with"] {
        let prompt = "A red fox sitting in a snowy forest at dawn, photo, detailed fur, soft light."
        let ea = try ZImageTextEncoder(weights: URL(fileURLWithPath: a), tokenizerDir: env.qwen21Tokenizer).encode(prompt).asType(.float32)
        let eb = try ZImageTextEncoder(weights: URL(fileURLWithPath: b), tokenizerDir: env.qwen21Tokenizer).encode(prompt).asType(.float32)
        let d = abs(ea - eb)
        print("Tokens", ea.dim(1), "relative mean", (d.mean() / abs(eb).mean()).item(Float.self),
              "min cosine per token (min)", ((ea * eb).sum(axis: -1) / (sqrt((ea * ea).sum(axis: -1)) * sqrt((eb * eb).sum(axis: -1)))).min().item(Float.self))
        exit(0)
    }
    if let dir = args["sampler-test"] {
        print(try SamplerDebug.run(cases: URL(fileURLWithPath: dir)))
        exit(0)
    }
    if let path = args["flux2-test"], let ref = args["ref"] {
        print(try MossDebug.runFlux2(transformer: URL(fileURLWithPath: path), ref: URL(fileURLWithPath: ref)))
        exit(0)
    }
    if let path = args["wan-vae-test"], let ref = args["ref"] {
        print(try MossDebug.runWanVAE(vae: URL(fileURLWithPath: path), ref: URL(fileURLWithPath: ref)))
        exit(0)
    }
    if let path = args["ltx-load-test"] {
        let model = try LTX2Transformer(url: URL(fileURLWithPath: path))
        print("LTX transformer loaded: \(model.layers) blocks")
        exit(0)
    }
    if let pkg = args["ltx-text-test"], let ref = args["ref"], let gemma = args["gemma"] {
        print(try MossDebug.runLTXText(gemma: URL(fileURLWithPath: gemma), package: URL(fileURLWithPath: pkg), ref: URL(fileURLWithPath: ref), prompt: args["prompt"] ?? ""))
        exit(0)
    }
    if let pkg = args["ltx-step-test"], let ref = args["ref"] {
        print(try MossDebug.runLTXStep(package: URL(fileURLWithPath: pkg), ref: URL(fileURLWithPath: ref)))
        exit(0)
    }
    if let pkg = args["ltx-decode-test"], let lat = args["latent"], let strip = args["strip"] {
        print(try MossDebug.runLTXDecode(package: URL(fileURLWithPath: pkg), latent: URL(fileURLWithPath: lat), ref: args["ref"].map { URL(fileURLWithPath: $0) }, strip: URL(fileURLWithPath: strip)))
        exit(0)
    }
    if let pkg = args["ltx-audio-test"], let ref = args["ref"] {
        print(try MossDebug.runLTXAudio(package: URL(fileURLWithPath: pkg), ref: URL(fileURLWithPath: ref)))
        exit(0)
    }
    if let img = args["arcface-test"], let buffalo = args["buffalo"] {
        // debug: ArcFace embedding (and optional projector tokens) of an image -> safetensors
        let (imgs, _) = try SDXLImages.load(url: URL(fileURLWithPath: img))
        let px = imgs.pixels[0]
        let af = try ArcFace(buffalo: URL(fileURLWithPath: buffalo))
        let t0 = Date()
        guard let e = try af.faceEmbedding(px, autoAdjust: args["as-is"] == nil) else { print("no face"); exit(1) }
        print(String(format: "ArcFace: %.2f s", Date().timeIntervalSince(t0)))
        var out = ["embedding": MLXArray(e)]
        if let p = args["projector"] { out["tokens"] = try ArcFace.project(projector: URL(fileURLWithPath: p), embedding: e) }
        try save(arrays: out, url: URL(fileURLWithPath: args["out"] ?? "/tmp/arcface.safetensors"))
        exit(0)
    }
    if let f = args["pth-dump"], let out = args["out"] {
        try save(arrays: try PthReader.load(URL(fileURLWithPath: f)), url: URL(fileURLWithPath: out))
        exit(0)
    }
    if let f = args["load-test"] {
        let t0 = Date()
        let w = try loadStoredWeights(URL(fileURLWithPath: f))
        print(String(format: "%d weights in %.1f s", w.count, Date().timeIntervalSince(t0)))
        exit(0)
    }
    if let f = args["te-test"], let tok = args["tok"] {
        var t0 = Date()
        func lap(_ s: String) { print(String(format: "%@: %.2f s", s, Date().timeIntervalSince(t0))); t0 = Date() }
        var dit: Qwen21Transformer?
        if let d = args["dit"] { dit = try Qwen21Transformer(url: URL(fileURLWithPath: d)); lap("dit") }
        _ = dit
        let te = try Qwen21TextEncoder(weights: URL(fileURLWithPath: f), tokenizerDir: URL(fileURLWithPath: tok))
        lap("load")
        eval(te.encode("A red fox sitting in fresh snow at golden hour, detailed fur, photograph")); lap("encode 1")
        eval(te.encode("A cat")); lap("encode 2")
        exit(0)
    }
    if let ref = args["moss-reference-test"] {
        print(try MossDebug.runMossReference(ref: URL(fileURLWithPath: ref)))
        print(try anyPaintSelfTest(URL(fileURLWithPath: ref)))
        exit(0)
    }
    if let ref = args["qwen21-edit-test"], let tok = args["tok"] {
        print(try MossDebug.runQwen21Edit(tokenizerDir: URL(fileURLWithPath: tok), ref: URL(fileURLWithPath: ref)))
        exit(0)
    }
    if let path = args["qwen21-bench"] {
        // transformer steps with random inputs (1024² -> 64×64 latent tokens); --out saves the last output
        let tr: Qwen21Transformer
        if path.hasSuffix(".json") {
            let shapes = try JSONDecoder().decode([String: [Int]].self, from: Data(contentsOf: URL(fileURLWithPath: path)))
            tr = Qwen21Transformer(randomShapes: shapes)
        } else { tr = try Qwen21Transformer(url: URL(fileURLWithPath: path)) }
        print("Neural Engine:", AneConfig.fraction, AneConfig.chipName())
        let side = Int(args["side"] ?? "64") ?? 64, steps = Int(args["steps"] ?? "4") ?? 4
        MLXRandom.seed(3)
        let latent = MLXRandom.normal([1, 64, side, side]), ctx = (MLXRandom.normal([1, 120, tr.contextDim]) * 0.5).asType(.bfloat16)
        eval(latent, ctx)
        var out = latent
        for i in 0 ..< steps {
            let t0 = Date()
            out = tr(latent, sigma: 1 - Float(i) / Float(steps + 1), context: ctx)
            eval(out)
            print(String(format: "Step %d: %.2f s", i, Date().timeIntervalSince(t0)))
        }
        if let o = args["out"] { try MLX.save(arrays: ["out": out], url: URL(fileURLWithPath: o)) }
        if let r = args["ref"] {
            let ref = try MLX.loadArrays(url: URL(fileURLWithPath: r))["out"]!
            let err = (out - ref).square().mean().item(Float.self), pow = ref.square().mean().item(Float.self)
            print(String(format: "Reference difference: PSNR estimate %.1f dB (rel. RMS %.4f)", 10 * log10(pow / err), (err / pow).squareRoot()))
        }
        exit(0)
    }
    if args["moss-bench"] != nil {
        // MOSS transformer steps with random weights (speed only): 1024² -> 64×64 latent
        let model = MossTransformer()
        model.update(parameters: model.parameters().mapValues { $0.asType(.bfloat16) })
        eval(model)
        print("Neural Engine:", AneConfig.fraction, AneConfig.chipName())
        let side = Int(args["side"] ?? "64") ?? 64, steps = Int(args["steps"] ?? "4") ?? 4
        let latent = MLXRandom.normal([1, 128, side, side]), ctx = MLXRandom.normal([1, 120, 4096]).asType(.bfloat16)
        eval(latent, ctx)
        for i in 0 ..< steps {
            let t0 = Date()
            let out = model(latent, timestep: 0.5, context: ctx)
            eval(out)
            print(String(format: "Step %d: %.2f s", i, Date().timeIntervalSince(t0)))
        }
        exit(0)
    }
    if args["gguf-selftest"] != nil {
        // random block data per format: compact (packed) weights must match the plain decode
        for t in [GGMLType.q4_0, .q4_1, .q4_K, .q5_0, .q5_1, .q5_K, .q6_K, .q3_K, .q2_K] {
            let n = 96, k = 512
            let (per, bytes) = GGUFFile.blockInfo(t)!
            var raw = [UInt8](repeating: 0, count: n * k / per * bytes)
            var rng: UInt64 = 0x9E3779B97F4A7C15
            for i in raw.indices {
                rng = rng &* 6364136223846793005 &+ 1442695040888963407
                let r = UInt8(truncatingIfNeeded: rng >> 33)
                // odd bytes = high bytes of the fp16 scale fields (all at even offsets): keep them small and finite
                raw[i] = i % 2 == 1 ? (r & 0x80) | (0x10 + (r & 0x1F)) : r
            }
            // keep fp16 scales small and finite: every block starts with (or contains) fp16 d/dmin
            let data = Data(raw)
            let plain = GGUFFile.decodeBlocks(data, type: t, shape: [n, k], keepQuantized: false).dense(.float32)
            let packed = GGUFFile.decodeBlocks(data, type: t, shape: [n, k], keepQuantized: true)
            let q = packed.dense(.float32)
            let finite = (abs(plain) .< 1e4)
            let err = MLX.where(finite, abs(q - plain), MLXArray(Float(0))).max().item(Float.self)
            let ref = MLX.where(finite, abs(plain), MLXArray(Float(0))).max().item(Float.self)
            if case .quantized(_, _, _, _, let bits, _) = packed { print("\(t): \(bits) bit, max err \(err) of \(ref)") } else { print("\(t): dense") }
        }
        exit(0)
    }
    if args["sdpa-bench"] != nil {
        let l = Int(args["l"] ?? "4352") ?? 4352, h = Int(args["h"] ?? "24") ?? 24, d = Int(args["d"] ?? "128") ?? 128
        let q = MLXRandom.normal([1, h, l, d]).asType(.bfloat16), k = MLXRandom.normal([1, h, l, d]).asType(.bfloat16), v = MLXRandom.normal([1, h, l, d]).asType(.bfloat16)
        eval(q, k, v)
        func bench(_ name: String, _ f: () -> MLXArray) {
            for _ in 0 ..< 3 { eval(f()) }
            let reps = 20, t0 = Date()
            for _ in 0 ..< reps { eval(f()) }
            let dt = Date().timeIntervalSince(t0) / Double(reps)
            print(String(format: "%-10@ %7.2f ms  %6.1f TFLOPS", name, dt * 1000, 4.0 * Double(l * l * d * h) / dt / 1e12))
        }
        if args["f32"] != nil {
            let qf = q.asType(.float32), kf = k.asType(.float32), vf = v.asType(.float32)
            eval(qf, kf, vf)
            bench("sdpa FP32") { MLXFast.scaledDotProductAttention(queries: qf, keys: kf, values: vf, scale: 0.088, mask: .none) }
        }
        bench("sdpa") { MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 0.088, mask: .none) }
        if args["check"] != nil {
            let qf = q.asType(.float32), kf = k.asType(.float32), vf = v.asType(.float32)
            var sc = matmul(qf, kf.transposed(0, 1, 3, 2)) * 0.088
            let causal = MLXArray(0 ..< Int32(l)).reshaped(l, 1) .>= MLXArray(0 ..< Int32(l)).reshaped(1, l)
            sc = MLX.where(causal, sc, MLXArray(-Float.infinity))
            let ref = matmul(softmax(sc, axis: -1), vf)
            let got = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 0.088, mask: .causal).asType(.float32)
            print("causal max abs diff:", abs(got - ref).max().item(Float.self), "ref max:", abs(ref).max().item(Float.self))
        }
        if args["causal"] != nil { bench("sdpa causal") { MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 0.088, mask: .causal) } }
        if args["arraymask"] != nil {
            let m = MLXArray.zeros([l, l], dtype: .bfloat16)
            bench("sdpa arraymask") { MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 0.088, mask: .array(m)) }
        }
        bench("explicit") { matmul(softmax(matmul(q, k.transposed(0, 1, 3, 2)) * 0.088, axis: -1), v) }
        let x = MLXRandom.normal([1, l, h * d]).asType(.bfloat16), sc = MLXRandom.normal([1, l, h * d]).asType(.bfloat16)
        eval(x, sc)
        bench("layernorm*s") { MLXFast.layerNorm(x.asType(.float32), weight: nil, bias: nil, eps: 1e-6).asType(.bfloat16) * (1 + sc) }
        exit(0)
    }
    if args["matmul-bench"] != nil {
        // GPU throughput of the big DiT matmuls: BF16 against MLX quantized (8/6/4 bit, affine and mxfp8/mxfp4)
        let m = Int(args["m"] ?? "4096") ?? 4096, k = Int(args["k"] ?? "3072") ?? 3072, n = Int(args["n"] ?? "12288") ?? 12288
        MLXRandom.seed(1)
        let x = MLXRandom.normal([m, k]).asType(.bfloat16), wt = (MLXRandom.normal([n, k]) * 0.02).asType(.bfloat16)
        eval(x, wt)
        func bench(_ name: String, _ f: () -> MLXArray) {
            for _ in 0 ..< 3 { eval(f()) }
            let reps = Int(args["reps"] ?? "20") ?? 20, t0 = Date()
            for _ in 0 ..< reps { eval(f()) }
            let dt = Date().timeIntervalSince(t0) / Double(reps)
            print(String(format: "%-14@ %7.2f ms  %6.1f TFLOPS", name, dt * 1000, 2.0 * Double(m * k * n) / dt / 1e12))
        }
        bench("bf16") { matmul(x, wt.T) }
        let x3 = x.reshaped(1, m, k)
        bench("bf16 3D") { matmul(x3, wt.T) }
        let wtc = wt.T.contiguous() ; eval(wtc)
        bench("bf16 KxN") { matmul(x, wtc) }
        bench("bf16 3D KxN") { matmul(x3, wtc) }
        let xs = (x * 1.5)
        bench("bf16 +ew") { matmul(x * 1.5, wt.T) }
        _ = xs
        bench("fp16") { matmul(x.asType(.float16), wt.asType(.float16).T) }
        for (bits, gs, mode) in [(8, 64, QuantizationMode.affine), (4, 64, .affine), (8, 32, .mxfp8), (4, 32, .mxfp4)] {
            let (wq, sc, bi) = quantized(wt, groupSize: gs, bits: bits, mode: mode)
            eval(wq, sc)
            if let bi { eval(bi) }
            bench("q\(bits) \(mode)") { quantizedMatmul(x, wq, scales: sc, biases: bi, transpose: true, groupSize: gs, bits: bits, mode: mode) }
        }
        exit(0)
    }
    if let a = args["crf-test"], let out = args["out"] {
        let img = try SDXLImages.load(url: URL(fileURLWithPath: a)).0.pixels[0]
        for q in [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6] {
            let r = try VideoWriter.h264RoundTrip(img, quality: q)
            let d = (r.asType(.float32) - img.asType(.float32))
            let mse = (d * d).mean().item(Float.self)
            print(String(format: "q %.2f PSNR %.2f", q, 10 * log10(255 * 255 / mse)))
            if q == 0.3 { try Image(r).save(url: URL(fileURLWithPath: out)) }
        }
        exit(0)
    }
    if let a = args["rife-test"], let b = args["b"], let out = args["out"] {
        let r = try RIFE(url: RIFE.defaultWeights()!)
        let i0 = try SDXLImages.load(url: URL(fileURLWithPath: a)).0.pixels[0].asType(.float32) / 255
        let i1 = try SDXLImages.load(url: URL(fileURLWithPath: b)).0.pixels[0].asType(.float32) / 255
        let t0 = Date()
        let m = r.interpolate(i0, i1, scale: Float(args["scale"] ?? "1") ?? 1)
        eval(m)
        print(String(format: "RIFE %.2f s", Date().timeIntervalSince(t0)))
        try save(arrays: ["mid": m], url: URL(fileURLWithPath: out))
        exit(0)
    }
    if let pkg = args["ltx-generate"], let gemma = args["gemma"], let out = args["out"] {
        let m = try LTX2Model(package: URL(fileURLWithPath: pkg), gemmaDir: URL(fileURLWithPath: gemma))
        if let up = args["upscaler"] { m.upscalerFile = URL(fileURLWithPath: up) }
        if let path = args["ltx-lora"] {
            let strength = args["ltx-lora-strength"].flatMap(Float.init) ?? 1
            try m.setLoRAs([LoRASpec(path: path, strength: strength)])
            print("  LTX LoRA: \(URL(fileURLWithPath: path).lastPathComponent) strength \(strength)")
        }
        if let gb = args["cache-gb"].flatMap(Double.init) { Memory.cacheLimit = Int(gb * 1e9) }
        let t0 = Date()
        let w = Int(args["width"] ?? "768") ?? 768, h = Int(args["height"] ?? "512") ?? 512, fr = Int(args["frames"] ?? "49") ?? 49
        let devSteps = args["dev"].flatMap(Int.init)
        let sig = devSteps.map { LTX2Guidance.schedule(steps: $0, tokens: (fr + 7) / 8 * (w / 32) * (h / 32)) } ?? LTX2Model.distilledSigmas
        if devSteps != nil { print("Sigmas:", sig.map { String(format: "%.4f", $0) }.joined(separator: " ")) }
        let v = try m.generate(prompt: args["prompt"] ?? "A red fox running through fresh snow, birds singing.", width: w,
                               height: h, frames: fr, fps: Double(args["fps"] ?? "24") ?? 24,
                               seed: UInt64(args["seed"] ?? "42") ?? 42, twoStage: args["two-stage"] != nil, sigmas: sig,
                               image: try args["image"].map { try SDXLImages.load(url: URL(fileURLWithPath: $0)).0.pixels[0] },
                               guidance: devSteps == nil ? nil : LTX2Guidance()) { i, n in print("  Step \(i)/\(n) after \(String(format: "%.1f", Date().timeIntervalSince(t0))) s"); return true }
        if args["ltx-lora"] != nil {
            print("  LTX LoRA: \(m.loraCounts.applied) applied, \(m.loraCounts.unmatched) unmatched")
            guard m.loraCounts.applied > 0 else { throw SDXLError.unsupported("No LTX LoRA weights matched") }
        }
        try VideoWriter.writeMP4(v, to: URL(fileURLWithPath: out))
        print(String(format: "completed in %.1f s, peak %.1f GB", Date().timeIntervalSince(t0), Double(Memory.peakMemory) / 1e9))
        exit(0)
    }
    if let path = args["grounded-test"], let ref = args["ref"], let prompt = args["prompt"] {
        print(try MossDebug.runKrea2Grounded(textEncoder: URL(fileURLWithPath: path), tokenizerDir: URL(fileURLWithPath: args["tokenizer"] ?? "Resources/qwen21/tokenizer"),
                                             ref: URL(fileURLWithPath: ref), prompt: prompt))
        exit(0)
    }
    if let path = args["ideogram-bench"], let lora = args["lora"] {
        print(try Ideogram4Debug.loraBench(transformer: URL(fileURLWithPath: path), lora: URL(fileURLWithPath: lora)))
        exit(0)
    }
    if let te = args["ideogram-magic"], let lora = args["lora"], let tok = args["tokenizer"] {
        // Magic-prompt check: text to image (--prompt, --ratio) or edit (--image)
        let enc = StandaloneTextEncoder.ideogram4(weights: URL(fileURLWithPath: te), tokenizerDir: URL(fileURLWithPath: tok))
        var images: [MLXArray] = [], sizes: [(Int, Int)] = []
        if let p = args["image"] {
            let img = try SDXLImages.load(url: URL(fileURLWithPath: p)).images
            var f = img.pixels[0 ..< 1].asType(.float32) / 255
            sizes.append((img.width, img.height))
            if max(img.width, img.height) > 1024 {
                let s = 1024 / Double(max(img.width, img.height))
                f = resizeImage(f, width: Int((Double(img.width) * s).rounded()), height: Int((Double(img.height) * s).rounded()), method: "lanczos")
            }
            images.append(f[0])
        }
        var s = TextSampling(); s.temperature = Float(args["temp"] ?? "0.7") ?? 0.7; s.doSample = s.temperature > 0; s.topK = 20; s.topP = 0.8; s.minP = 0; s.repetitionPenalty = 1; s.seed = UInt64(args["seed"] ?? "0") ?? 0
        let t0 = Date()
        var n = 0
        let out = try enc.magicPrompt!(args["prompt"] ?? "a cozy bakery at dawn with a chalkboard sign saying FRESH BREAD", images.isEmpty ? (args["ratio"] ?? "auto") : "",
                                       images, sizes, [LoRASpec(path: lora, strength: 1)], 2048, s) { _, _ in n += 1; return true }
        print(String(format: "%d Tokens, %.1f s", n, Date().timeIntervalSince(t0)))
        print(out)
        exit(0)
    }
    if let path = args["ideogram-load"], let te = args["te"], let tok = args["tokenizer"] {
        print(try Ideogram4Debug.loadCheck(transformer: URL(fileURLWithPath: path), textEncoder: URL(fileURLWithPath: te),
                                           tokenizerDir: URL(fileURLWithPath: tok)))
        exit(0)
    }
    if let path = args["h3-files"], let te = args["te"], let vae = args["vae"], let tok = args["tokenizer"] {
        print(try MiniMaxH3Debug.files(transformer: URL(fileURLWithPath: path), textEncoder: URL(fileURLWithPath: te), vae: URL(fileURLWithPath: vae),
                                       tokenizerDir: URL(fileURLWithPath: tok), prompt: args["prompt"] ?? "A red apple"))
        exit(0)
    }
    if let dir = args["h3-test"] {
        print(try MiniMaxH3Debug.run(directory: URL(fileURLWithPath: dir)))
        exit(0)
    }
    if let path = args["ideogram-test"], let ref = args["ref"] {
        print(try Ideogram4Debug.run(transformer: URL(fileURLWithPath: path), ref: URL(fileURLWithPath: ref)))
        exit(0)
    }
    if let path = args["krea2-test"], let ref = args["ref"] {
        print(try MossDebug.runKrea2(transformer: URL(fileURLWithPath: path), ref: URL(fileURLWithPath: ref)))
        exit(0)
    }
    if let path = args["te-ref-test"], let ref = args["ref"], let prompt = args["prompt"] {
        let tok = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath().deletingLastPathComponent()
        let dir = args["tokenizer"].map { URL(fileURLWithPath: $0) } ?? tok.appending(path: "ComfyUI-S_ComfySwiftServer.bundle/Contents/Resources/qwen21/tokenizer")
        print(try MossDebug.runKrea2Text(textEncoder: URL(fileURLWithPath: path), tokenizerDir: dir, ref: URL(fileURLWithPath: ref), prompt: prompt))
        exit(0)
    }
    if let path = args["zimage-test"], let ref = args["ref"] {
        print(try MossDebug.runZImage(transformer: URL(fileURLWithPath: path), ref: URL(fileURLWithPath: ref)))
        exit(0)
    }
    if let ref = args["gguf-blocks-test"] {
        let r = try loadArrays(url: URL(fileURLWithPath: ref))
        let types: [String: GGMLType] = ["Q4_0": .q4_0, "Q4_1": .q4_1, "Q5_0": .q5_0, "Q5_1": .q5_1, "Q4_K": .q4_K, "Q5_K": .q5_K,
                                         "Q6_K": .q6_K, "Q2_K": .q2_K, "Q3_K": .q3_K]
        for (name, t) in types.sorted(by: { $0.key < $1.key }) {
            guard let raw = r[name + ".raw"], let expect = r[name + ".ref"] else { continue }
            let bytes = Data(raw.asArray(UInt8.self))
            let per = expect.dim(1), rows = expect.dim(0)
            // as a [rows, per] weight: rows of whole blocks
            let w = GGUFFile.decodeBlocks(bytes, type: t, shape: [rows, per])
            var kind = "BF16"
            if case .quantized = w { kind = "MLX 4 Bit" }
            let got = w.dense(.float32)
            let rel = (abs(got - expect).max() / abs(expect).max()).item(Float.self)
            print(name, kind, "maximum difference relative to range:", rel)
        }
        exit(0)
    }
    if let path = args["gguf-test"], let ref = args["ref"] {
        let g = try GGUFFile(url: URL(fileURLWithPath: path))
        print("Architecture:", g.architecture ?? "?", "Tensors:", g.tensors.count)
        for (name, r) in try loadArrays(url: URL(fileURLWithPath: ref)) {
            let w = try g.weight(name)
            let mine = w.dense(.float32)
            let d = abs(mine - r).max().item(Float.self)
            var kind = "dense"
            if case .quantized = w { kind = "quantized" }
            let x = MLXRandom.normal([3, r.dim(-1)]).asType(.float16)
            let y = w.linear(x.asType(r.dim(-1) == mine.dim(-1) ? .float16 : .float16)).asType(.float32)
            let yr = matmul(x.asType(.float32), r.T)
            print(name, g.tensors[name]!.type, r.shape, kind, "max weight difference", d,
                  "Linear rel.", (abs(y - yr).mean() / abs(yr).mean()).item(Float.self))
        }
        exit(0)
    }
    if let size = args["qwen21-vae-bench"] {
        let n = Int(size) ?? 1024
        let vae = try Qwen21VAE(url: env.modelsRoot.appending(path: "vae/qwen_image_2.1_vae_bf16.safetensors"))
        Memory.cacheLimit = Int(ProcessInfo.processInfo.environment["CACHE_GB"].flatMap(Double.init).map { $0 * 1e9 } ?? 2e9)
        let lat = MLXRandom.normal([1, 64, n / 16, n / 16])
        eval(lat)
        let base = Memory.activeMemory
        Memory.peakMemory = 0
        let t0 = Date()
        _ = vae.decodeRaw(lat)
        print(String(format: "VAE %d²: %.2f s, peak above baseline %.1f GB, baseline %.1f GB", n, Date().timeIntervalSince(t0),
                     Double(Memory.peakMemory - base) / 1e9, Double(base) / 1e9))
        exit(0)
    }
    if let ref = args["qwen21-test"] {
        print(try MossDebug.runQwen21(models: env.modelsRoot, tokenizerDir: env.qwen21Tokenizer, refDir: URL(fileURLWithPath: ref)))
        exit(0)
    }
    if args["moss-noise-test"] != nil {
        let n = TorchRandom.randn([1, 128, 4, 4], seed: 42)
        print("noise", n.reshaped(-1)[..<6].asArray(Float.self), n.reshaped(-1)[2040...].asArray(Float.self))
        for s in ["moss", "simple", "normal", "sgm_uniform"] { print(s, try MossModel.curve(s, steps: 8)) }
        exit(0)
    }
    if let t = args["moss-test"], let ref = args["ref"] {
        print(try MossDebug.run(transformer: URL(fileURLWithPath: t), ref: URL(fileURLWithPath: ref)))
        exit(0)
    }
    if let path = args["debug-pooled"] {
        let m = try SDXLModel(packageURL: URL(fileURLWithPath: path), configDir: env.configDir)
        let c = try m.encode("a red fox sitting in a snowy forest")
        print("pooled", c.pooled.asType(.float32)[0, ..<6].asArray(Float.self), "norm", sqrt((c.pooled.asType(.float32) * c.pooled.asType(.float32)).sum()).item(Float.self))
        print("context", c.context.asType(.float32)[0, 1, ..<4].asArray(Float.self), c.context.asType(.float32)[0, 1, 768 ..< 772].asArray(Float.self))
        exit(0)
    }
}
