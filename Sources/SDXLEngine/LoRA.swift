// LoRA support for SDXL: kohya (SGM or diffusers names), diffusers/PEFT files and SDMLX
// acceleration patches (.sdmlxpatch). LoRAs are merged into the weights; the original weights
// are kept so a different LoRA set can be applied without reloading the model.

import Foundation
import MLX
import MLXNN

public struct LoRASpec: Hashable, Sendable {
    public let path: String
    public let strength: Float
    /// Only inside this box of the picture (MOSS regional LoRA)
    public var region: LoRARegion?
    /// Strength over the image sampling steps; replaces `strength`, which is 1 then
    public var schedule: StrengthSchedule?
    /// The LoRA that sits inside a FaceID IP-Adapter file (`path` is the adapter)
    public var insideIPAdapter = false
    public init(path: String, strength: Float, region: LoRARegion? = nil, schedule: StrengthSchedule? = nil, insideIPAdapter: Bool = false) {
        self.path = path
        self.strength = schedule == nil ? strength : 1
        self.region = region
        self.schedule = schedule
        self.insideIPAdapter = insideIPAdapter
    }
}

/// Where a LoRA module lands in our model: parameter key, and which slice of the LoRA output it gets.
struct LoRATarget {
    let key: String
    let part: Int  // index of the row slice (ff.net.0.proj is split in two)
    let parts: Int
}

enum LoRAComponent: Hashable { case unet, clipL, clipG }

/// Converts a diffusers SDXL UNet module path to the original SGM path used by most kohya SDXL LoRAs.
func sgmName(forDiffusers name: String) -> String? {
    let p = name.split(separator: ".").map(String.init)
    func rest(_ from: Int) -> String { p.count > from ? "." + p[from...].joined(separator: ".") : "" }
    func resnetRest(_ from: Int) -> String? {
        guard p.count > from else { return "" }
        let map = ["norm1": "in_layers.0", "conv1": "in_layers.2", "time_emb_proj": "emb_layers.1",
                   "norm2": "out_layers.0", "conv2": "out_layers.3", "conv_shortcut": "skip_connection"]
        guard let m = map[p[from]] else { return nil }
        return "." + m + (p.count > from + 1 ? "." + p[(from + 1)...].joined(separator: ".") : "")
    }
    switch p.first {
    case "conv_in": return "input_blocks.0.0" + rest(1)
    case "conv_out": return "out.2" + rest(1)
    case "conv_norm_out": return "out.0" + rest(1)
    case "time_embedding":
        guard p.count > 1 else { return nil }
        return (p[1] == "linear_1" ? "time_embed.0" : "time_embed.2") + rest(2)
    case "add_embedding":
        guard p.count > 1 else { return nil }
        return (p[1] == "linear_1" ? "label_emb.0.0" : "label_emb.0.2") + rest(2)
    case "down_blocks":
        guard p.count > 3, let d = Int(p[1]), let l = Int(p[3]) else { return nil }
        switch p[2] {
        case "resnets": return resnetRest(4).map { "input_blocks.\(1 + 3 * d + l).0" + $0 }
        case "attentions": return "input_blocks.\(1 + 3 * d + l).1" + rest(4)
        case "downsamplers": return "input_blocks.\(3 + 3 * d).0.op" + rest(5)
        default: return nil
        }
    case "mid_block":
        guard p.count > 2, let l = Int(p[2]) else { return nil }
        if p[1] == "resnets" { return resnetRest(3).map { "middle_block.\(l == 0 ? 0 : 2)" + $0 } }
        if p[1] == "attentions" { return "middle_block.1" + rest(3) }
        return nil
    case "up_blocks":
        guard p.count > 3, let u = Int(p[1]), let l = Int(p[3]) else { return nil }
        switch p[2] {
        case "resnets": return resnetRest(4).map { "output_blocks.\(3 * u + l).0" + $0 }
        case "attentions": return "output_blocks.\(3 * u + l).1" + rest(4)
        case "upsamplers": return "output_blocks.\(3 * u + 2).\(u < 2 ? 2 : 1).conv" + rest(5)
        default: return nil
        }
    default: return nil
    }
}

func kohyaName(_ prefix: String, _ dotted: String) -> String {
    prefix + dotted.replacingOccurrences(of: ".", with: "_")
}

/// One LoRA module read from a file: factors in their file layout.
struct LoRAModule {
    var down: MLXArray?
    var up: MLXArray?
    var alpha: Float?
    var mlxLayout = false  // SDMLX patches store conv factors channel-last already
    var splitIndex: Int?  // SDMLX patches: factors already split for ff.net.0.proj
}

/// Reads a LoRA file into modules keyed by kohya-style names (lora_unet_..., lora_te1_..., lora_te2_...).
func readLoRAFile(_ url: URL) throws -> [String: LoRAModule] {
    var modules: [String: LoRAModule] = [:]

    if url.pathExtension == "sdmlxpatch" {
        let manifest = try JSONSerialization.jsonObject(with: Data(contentsOf: url.appending(path: "manifest.json"))) as? [String: Any] ?? [:]
        let arrays = try loadArrays(url: url.appending(path: "patch.safetensors"))
        for m in manifest["modules"] as? [[String: Any]] ?? [] {
            guard let target = m["target"] as? String, let source = m["source_prefix"] as? String else { continue }
            let base = target.hasSuffix(".weight") ? String(target.dropLast(7)) : target
            var mod = LoRAModule()
            mod.down = arrays[base + ".lora_down"]
            mod.up = arrays[base + ".lora_up"]
            mod.alpha = arrays[base + ".alpha"]?.item(Float.self) ?? (m["alpha"] as? NSNumber)?.floatValue
            mod.mlxLayout = true
            mod.splitIndex = (m["split_index"] as? NSNumber)?.intValue
            let key = mod.splitIndex.map { "\(source)#\($0)" } ?? source
            modules[key] = mod
        }
        return modules
    }

    let arrays = try loadArrays(url: url)
    for (rawKey, value) in arrays {
        var key = rawKey
        var kind = ""
        for (suffix, k) in [(".lora_down.weight", "down"), (".lora_up.weight", "up"), (".lora.down.weight", "down"),
                            (".lora.up.weight", "up"), (".lora_A.weight", "down"), (".lora_B.weight", "up"),
                            (".lora_A.default.weight", "down"), (".lora_B.default.weight", "up"), (".alpha", "alpha")]
        where key.hasSuffix(suffix) {
            key = String(key.dropLast(suffix.count))
            kind = k
            break
        }
        if kind.isEmpty { continue }
        // Normalize to kohya names
        let name: String
        if key.hasPrefix("lora_unet_") || key.hasPrefix("lora_te1_") || key.hasPrefix("lora_te2_") {
            name = key
        } else if key.hasPrefix("unet.") {
            name = kohyaName("lora_unet_", String(key.dropFirst(5)))
        } else if key.hasPrefix("text_encoder_2.") {
            name = kohyaName("lora_te2_", String(key.dropFirst(15)))
        } else if key.hasPrefix("text_encoder.") {
            name = kohyaName("lora_te1_", String(key.dropFirst(13)))
        } else {
            name = kohyaName("lora_unet_", key)
        }
        var m = modules[name] ?? LoRAModule()
        switch kind {
        case "down": m.down = value
        case "up": m.up = value
        default: m.alpha = value.asType(.float32).item(Float.self)
        }
        modules[name] = m
    }
    return modules
}

func readLoRA(_ spec: LoRASpec) throws -> [String: LoRAModule] {
    let url = URL(fileURLWithPath: spec.path)
    return spec.insideIPAdapter ? try IPAdapter.cached(url).loraModules() : try readLoRAFile(url)
}

extension SDXLModel {
    /// Builds the kohya-name lookup from the package's diffusers keys and our remapped keys.
    static func loraTargets(diffusersKeys: [String], remap: (String, MLXArray) -> [(String, MLXArray)],
                            prefix: String, sgm: Bool) -> [String: [LoRATarget]] {
        var out: [String: [LoRATarget]] = [:]
        let dummy = MLXArray.zeros([2, 2])
        for k in diffusersKeys where k.hasSuffix(".weight") {
            let module = String(k.dropLast(7))
            let mapped = remap(k, dummy).map(\.0)
            guard !mapped.isEmpty else { continue }
            let targets = mapped.enumerated().map { LoRATarget(key: $0.element, part: $0.offset, parts: mapped.count) }
            out[kohyaName(prefix, module)] = targets
            if sgm, let s = sgmName(forDiffusers: module) { out[kohyaName(prefix, s)] = targets }
        }
        return out
    }

    /// Applies the given LoRA sets. Cheap when nothing changed.
    /// nil leaves that part as it is.
    public func applyLoRAs(unet unetSet: [LoRASpec]?, clip clipSet: [LoRASpec]?) throws {
        if let all = unetSet { try installScheduledLoRAs(all.filter { $0.schedule != nil }) }
        if let unetSet = unetSet?.filter({ $0.schedule == nil }), unetSet != appliedUNetLoRAs {
            // Text encoders are freed for sampling anyway; do it before merging to keep the peak low
            if policy.unloadTextEncoders { unloadTextEncoders() }
            try apply(unetSet, components: [.unet])
            appliedUNetLoRAs = unetSet
        }
        if let clipSet, clipSet != appliedClipLoRAs {
            try apply(clipSet, components: [.clipL, .clipG])
            appliedClipLoRAs = clipSet
            textCache.removeAll()
        }
    }

    private func module(_ c: LoRAComponent) throws -> Module {
        switch c {
        case .unet: return unet
        case .clipL: return try clipL
        case .clipG: return try clipG
        }
    }

    private func apply(_ set: [LoRASpec], components: Set<LoRAComponent>) throws {
        // 1. Restore original weights of these components (from the in-memory copy or from disk)
        for c in components {
            let prefix = "\(c)|"
            let keys = patchedKeys.filter { $0.hasPrefix(prefix) }
            if keys.isEmpty { continue }
            var fromDisk: [(ours: String, key: String, part: Int)] = []
            var params: [(String, MLXArray)] = []
            for k in keys {
                let ours = String(k.dropFirst(prefix.count))
                if let b = baseWeights[k] { params.append((ours, b)) } else if let src = weightSource[k] {
                    fromDisk.append((ours, src.key, src.part))
                }
            }
            let remap: (String, MLXArray) -> [(String, MLXArray)] = c == .unet ? unetRemap : clipRemap
            if !fromDisk.isEmpty {
                let arrays = try componentArrays(c == .unet ? .unet : c == .clipL ? .clipL : .clipG)  // lazy
                for chunk in stride(from: 0, to: fromDisk.count, by: 64).map({ Array(fromDisk[$0 ..< min($0 + 64, fromDisk.count)]) }) {
                    var batch: [(String, MLXArray)] = []
                    for it in chunk {
                        guard let v = arrays[it.key] else { continue }
                        let mapped = remap(it.key, v.asType(dType))
                        if it.part < mapped.count { batch.append((it.ours, mapped[it.part].1)) }
                    }
                    try module(c).update(parameters: ModuleParameters.unflattened(batch), verify: .none)
                    eval(batch.map(\.1))
                }
            }
            if !params.isEmpty {
                try module(c).update(parameters: ModuleParameters.unflattened(params), verify: .none)
            }
            patchedKeys.subtract(keys)
            Memory.clearCache()
        }
        if set.isEmpty { return }

        // 2. Sum all deltas per parameter (fp32)
        var current: [LoRAComponent: [String: MLXArray]] = [:]
        for c in components { current[c] = Dictionary(uniqueKeysWithValues: try module(c).parameters().flattened()) }
        var deltas: [LoRAComponent: [String: MLXArray]] = [:]
        var unmatched = 0, matched = 0
        var mismatchedFiles: [String] = []

        for spec in set where spec.strength != 0 {
            let modules = try readLoRA(spec)
            let matchedBefore = matched
            defer {
                // A file that fits nothing here is almost always a LoRA for another model family.
                if matched == matchedBefore, components.contains(.unet),
                   !modules.keys.contains(where: { $0.hasPrefix("lora_te") }) {
                    mismatchedFiles.append(URL(fileURLWithPath: spec.path).lastPathComponent)
                }
            }
            for (name, m) in modules {
                guard let down = m.down, let up = m.up else { continue }
                var lookupName = name
                var splitIndex = m.splitIndex
                if let hash = name.firstIndex(of: "#") {
                    lookupName = String(name[..<hash])
                    splitIndex = Int(name[name.index(after: hash)...])
                }
                let (component, table): (LoRAComponent, [String: [LoRATarget]])
                if lookupName.hasPrefix("lora_te1_") { (component, table) = (.clipL, clipLTargets) }
                else if lookupName.hasPrefix("lora_te2_") { (component, table) = (.clipG, clipGTargets) }
                else { (component, table) = (.unet, unetTargets) }
                guard components.contains(component), let targets = table[lookupName] else {
                    if components.contains(component) {
                        unmatched += 1
                        if unmatched <= 5 { print("LoRA: unmatched: \(lookupName)") }
                    }
                    continue
                }
                let rank = Float(down.dim(0))
                let scale = spec.strength * (m.alpha ?? rank) / rank
                var d = down.asType(.float32)
                if d.ndim == 4 {
                    if !m.mlxLayout { d = d.transposed(0, 2, 3, 1) }
                    d = d.reshaped(d.dim(0), -1)
                }
                var u = up.asType(.float32)
                if u.ndim == 4 { u = u.reshaped(u.dim(0), -1) }
                var full = matmul(u, d) * scale

                let chosen: [(LoRATarget, MLXArray)]
                if let s = splitIndex {
                    guard s < targets.count else { unmatched += 1; continue }
                    chosen = [(targets[s], full)]
                } else if targets.count > 1 {
                    let rows = full.dim(0) / targets.count
                    chosen = targets.map { ($0, full[($0.part * rows) ..< (($0.part + 1) * rows)]) }
                } else {
                    chosen = [(targets[0], full)]
                }
                for (t, delta) in chosen {
                    guard let w = current[component]?[t.key], w.size == delta.size else { unmatched += 1; continue }
                    full = delta.reshaped(w.shape)
                    deltas[component, default: [:]][t.key] = (deltas[component]?[t.key]).map { $0 + full } ?? full
                    matched += 1
                }
            }
        }

        if !mismatchedFiles.isEmpty {
            // Leave the model clean and report which file does not fit
            appliedUNetLoRAs = []
            try apply([], components: components)
            throw SDXLError.unsupported("Incompatible SDXL LoRA: \(mismatchedFiles.joined(separator: ", "))")
        }

        // 3. Write merged weights in small batches (keeps the memory peak low), remembering the originals
        for c in Array(deltas.keys) {
            // Batches of about 8 M weights: each needs a few fp32 temporaries while merging.
            // Entries are moved out as they are used: an evaluated delta held by a reference stays in memory.
            var chunks: [[(key: String, value: MLXArray)]] = [[]]
            var size = 0
            for item in deltas.removeValue(forKey: c) ?? [:] {
                if size > 8_000_000 { chunks.append([]); size = 0 }
                chunks[chunks.count - 1].append(item)
                size += item.value.size
            }
            while !chunks.isEmpty {
                let chunk = chunks.removeFirst()
                var params: [(String, MLXArray)] = []
                for (k, delta) in chunk {
                    let bk = "\(c)|\(k)"
                    let current = current[c]![k]!
                    var base = baseWeights[bk] ?? current
                    if policy.keepLoRABaseInMemory && baseWeights[bk] == nil {
                        // Module.update overwrites arrays in place, so keep a real copy of the original.
                        base = current * 1
                        eval(base)
                        baseWeights[bk] = base
                    }
                    patchedKeys.insert(bk)
                    params.append((k, (base.asType(.float32) + delta).asType(base.dtype)))
                }
                eval(params.map(\.1))
                try module(c).update(parameters: ModuleParameters.unflattened(params), verify: .none)
            }
            Memory.clearCache()
        }
        lastLoRAReport = (matched, unmatched)
        print("LoRA \(components.map { "\($0)" }.sorted()): \(set.count) file(s), \(matched) weights updated, \(unmatched) unmatched")
    }
}
