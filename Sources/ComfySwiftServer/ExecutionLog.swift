import Foundation
import MLX
import SDXLEngine

/// One counter per executing node. Use reported work units, not the requested
/// step count (tiles, masked sampling, previews and multi-stage video can differ).
struct NodeProgressLog {
    private var start: TimeInterval
    private var lastPrint: TimeInterval = -.infinity
    private var previous = 0
    private var maximum = 0

    init(now: TimeInterval = ProcessInfo.processInfo.systemUptime) { start = now }

    mutating func line(_ value: Int, of total: Int, now: TimeInterval = ProcessInfo.processInfo.systemUptime) -> String? {
        guard total > 0, (0...total).contains(value) else { return nil }
        if previous == value && total == maximum { return nil }
        if previous > value || (maximum != 0 && maximum != total) {
            start = now
            lastPrint = -.infinity
        }
        previous = value
        maximum = total
        guard value == total || now - lastPrint >= 0.25 else { return nil }
        lastPrint = now
        let elapsed = max(now - start, 0)
        let fraction = Double(value) / Double(total)
        let filled = Int(fraction * 16)
        let bar = String(repeating: "█", count: filled) + String(repeating: "░", count: 16 - filled)
        let percent = String(format: "%3d%%", Int(fraction * 100))
        let prefix = "\(percent) |\(bar)| \(value)/\(total)"
        guard value > 0 && elapsed > 0 else { return prefix }
        let seconds = elapsed / Double(value)
        let rate = seconds >= 1 ? String(format: "%.2f s/it", seconds) : String(format: "%.2f it/s", 1 / seconds)
        func clock(_ duration: Double) -> String {
            let time = Int(min(duration, 86_400 * 365))
            return String(format: "%02d:%02d", time / 60, time % 60)
        }
        return "\(prefix) [\(clock(elapsed))<\(clock(seconds * Double(total - value))), \(rate)]"
    }
}

/// Log a narrow set of technical inputs. Never dump a workflow, a prompt or
/// a node title. A linked parameter may be a resolved Value rather than JSON.
func logNodeSettings(_ cls: String, id: String, inputs: [String: Any]) {
    func clean(_ s: String) -> String {
        String(s.components(separatedBy: .controlCharacters).joined().prefix(180))
    }
    for (key, label) in [("ckpt_name", "Checkpoint"), ("unet_name", "UNet"), ("text_encoder_name", "Text encoder"),
                         ("clip_name", "CLIP"), ("vae_name", "VAE")] {
        if let name = stringInput(inputs, key), !name.isEmpty {
            log("  \(label): \(clean((name as NSString).lastPathComponent))")
        }
    }
    guard inputs["steps"] != nil || inputs["sampling_mode"] != nil || cls.lowercased().contains("sampler") else { return }
    let model = (inputs["sdmlx_model"] ?? inputs["mlx_model"] ?? inputs["model"]) as? Value
    var selection: [String: String] = [:]
    if case .data(let zoo)? = inputs["sampler_zoo"] as? Value {
        selection = zoo as? [String: String] ?? [:]
    }
    var details = ["\(cls) #\(id)"]
    if let plan = KreaTurboSteps(inputs) {
        let count = plan.mode == .fixed ? "\(plan.count)/\(KreaTurboSteps.total)" : String(plan.count)
        details += ["Krea 2 " + plan.mode.rawValue, "euler", "\(count) steps"]
    } else {
        for key in ["sampler_name", "scheduler", "sampling_mode"] {
            if let s = selection[key] ?? stringInput(inputs, key) { details.append(key == "sampling_mode" ? "sampling " + clean(s) : clean(s)) }
        }
        // LTX resolves its own stage counts after reading the optional sigma inputs.
        if cls != "SDMLXLTX2Sampler", let n = asInt(inputs["steps"]) { details.append("\(n) steps") }
    }
    if let cfg = asDouble(inputs["cfg"]) {
        details.append(String(format: "CFG %.4g", asBool(inputs["force_no_cfg"]) == true ? 1.0 : cfg))
    }
    if let d = asDouble(inputs["denoise"]) { details.append(String(format: "denoise %.4g", d)) }
    if let seed = asUInt64(inputs["seed"] ?? inputs["noise_seed"]) { details.append("seed \(seed)") }
    if case .ltxPlan(let plan)? = inputs["latent_image"] as? Value {
        details.append("\(plan.width)×\(plan.height), \(plan.frames) frames at \(plan.fps) fps")
    } else if case .latent(let latent)? = inputs["latent_image"] as? Value {
        details.append(pixelSize(latent.width, latent.height))
    } else if case .flowLatent(let latent, _, _)? = inputs["latent_image"] as? Value,
              case .flow(let ref)? = model, latent.ndim == 4 {
        details.append(pixelSize(latent.dim(3) * ref.model.latentFactor, latent.dim(2) * ref.model.latentFactor))
    }
    log("  " + details.joined(separator: " · "))

    let adapters: [LoRASpec]
    switch model {
    case .model(let ref): adapters = ref.unetLoRAs
    case .flow(let ref): adapters = ref.loras
    case .ltxModel(_, let loras, _): adapters = loras
    default: return
    }
    for lora in adapters {
        let strength = lora.schedule == nil ? String(format: "%.4g", lora.strength) : "scheduled"
        log("  LoRA: \(clean((lora.path as NSString).lastPathComponent)) · strength \(strength)")
    }
}

func pixelSize(_ width: Int, _ height: Int) -> String {
    "\(width)×\(height) (" + String(format: "%.2f MP", Double(width) * Double(height) / 1e6) + ")"
}

func logHiresFix(_ image: SDXLImages, _ w: Int, _ h: Int, masked: Bool) {
    log("  Hires Fix · \(pixelSize(image.width, image.height)) → \(pixelSize(w, h)) · \(masked ? "masked" : "unmasked")")
}
