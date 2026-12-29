// Common interface of the flow-matching image models (MOSS Image, Qwen Image 2.1) for the server nodes.

import Foundation
import MLX
import MLXRandom

public protocol FlowTextEncoding: AnyObject {
    var family: String { get }
    func encodeText(_ text: String) throws -> MLXArray
    func releaseTextEncoder()
}

public protocol FlowImageModel: FlowTextEncoding {
    var displayName: String { get }
    /// The files this model was loaded from
    var transformerURL: URL { get }
    var textEncoderURL: URL? { get }
    var vaeURL: URL? { get }
    var policy: MemoryPolicy { get set }
    /// Latent channels and spatial factor of the model's own latent ([B, C, H/f, W/f]).
    var latentChannels: Int { get }
    /// Pixels per latent position (16 for MOSS / Qwen 2.1, 8 for Z-Image).
    var latentFactor: Int { get }
    var defaultScheduler: String { get }
    static var schedulers: [String] { get }
    /// Sigma curve (with trailing 0). `shift` overrides the model's default flow shift (ModelSamplingAuraFlow/SD3).
    func sigmas(_ scheduler: String, steps: Int, shift: Double?) throws -> [Float]
    /// ComfyUI percent_to_sigma for start/end percentages.
    func percentToSigma(_ percent: Double, shift: Double?) -> Float
    /// Model output (ComfyUI velocity). `skipLayers`: main blocks to skip (Skip Layer Guidance).
    func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, skipLayers: Set<Int>) -> MLXArray
    /// Reference latents (image edit, ComfyUI ReferenceLatent); only models with `supportsReferences`.
    var supportsReferences: Bool { get }
    func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, references: [MLXArray], skipLayers: Set<Int>) -> MLXArray
    /// Decodes with the model's own VAE (SDMLX packages); throws when the model was loaded without one.
    func decode(_ latent: MLXArray) throws -> SDXLImages
    /// Encodes images with the model's own VAE (SDMLX packages).
    func encodeImages(_ images: SDXLImages) throws -> MLXArray
    /// The same for one float image [1, H, W, 3] in [-1, 1] whose size fits the VAE.
    func encodePixels(_ pixels: MLXArray) throws -> MLXArray
    /// Sets the LoRAs of the next sampling runs (empty = none). Returns (applied modules, unmatched modules).
    func setLoRAs(_ specs: [LoRASpec]) throws -> (applied: Int, unmatched: Int)
    /// Called before the first sampling step (lazily loaded models load here, after the text encoding).
    func prepareForSampling() throws
    /// The sigmas of this run (for models whose output depends on the step's end as well).
    func setSigmaSchedule(_ sigmas: [Float])
    /// Throws what went wrong inside `velocity` (reading weights from disk); called after every step.
    func checkSampling() throws
    /// Called after the last sampling step, also after errors: frees what only this run needed.
    func finishSampling()
    /// ComfyUI latent_format.process_in / process_out: LATENT space -> the space the model samples in, and back
    /// (identity for all families except Ideogram 4.6, whose model latent is the FLUX.2 latent with its own statistics).
    func latentIn(_ latent: MLXArray) -> MLXArray
    func latentOut(_ latent: MLXArray) -> MLXArray
}

/// ComfyUI latent2rgb preview factors (comfy/latent_formats.py) for the flow families.
public enum FlowPreview {
    /// Video component of ComfyUI's LTXAV preview (comfy/latent_formats.py, GPL-3.0).
    /// [time,height,width,128] -> uint8 [time,height,width,3].
    public static func ltxRGB(_ frames: MLXArray) -> MLXArray {
        let factors: [Float] = [
            0.001135, -0.010555, -0.004925, -0.008019, -0.006231, -0.005564, 0.012637, 0.005605, 0.012713, 0.023454, 0.020771, 0.017844,
            -0.01194, -0.000932, 0.009292, 0.018602, 0.011018, 0.013969, -0.036369, -0.046631, -0.057898, -0.031919, 0.000131, 0.015214,
            0.014519, 0.021041, 0.015325, 0.018889, 0.016149, -0.002836, -0.003784, -0.006057, -0.008195, 0.013262, 0.030259, 0.029775,
            0.050465, 0.050366, 0.025255, 0.018628, 0.007691, 0.002893, -0.015698, -0.008451, -0.000676, -0.0136, -0.012587, -0.004437,
            0.012482, 0.021469, 0.027913, -0.018241, -0.013488, -0.010975, 0.013828, 0.012568, 0.021984, 0.017911, 0.006552, 0.005567,
            0.026769, 0.006803, -0.00936, -0.006794, -0.008447, -0.013921, 0.029708, 0.018671, 0.022811, -0.014732, -0.019169, 0.000903,
            0.019607, 0.032595, 0.053409, -0.003721, 0.003976, 0.010364, -0.020193, -0.026076, -0.036068, -0.002328, 0.006527, 0.013052,
            0.017171, 0.009224, 0.006548, 0.001104, -0.000591, 0.000147, -0.000217, 0.011834, 0.017945, -0.015329, -0.012463, -0.006178,
            -0.009478, -0.00868, -0.004107, -0.005565, -0.006006, -0.001493, 0.009451, 0.008794, 0.013207, -0.009989, -0.008027, -0.009568,
            -0.001505, -0.008805, -0.006828, 0.001105, 0.008999, 0.009079, 0.025935, 0.016426, 0.008036, 0.006313, 0.000694, -0.006039,
            -0.001893, -0.006951, -0.00956, -0.007082, -0.002566, -0.007152, -0.005231, 0.004829, 0.00822, -0.004333, 0.001251, -0.004852,
            -0.017024, -0.01273, -0.007457, 0.024988, 0.032963, 0.036556, 0.013697, 0.012278, 0.009979, -0.013751, -0.008369, -0.015446,
            -0.009348, -0.001047, 0.007622, -0.003135, -0.00335, -0.003766, 0.007436, 0.004957, 0.01048, 0.018315, 0.022066, 0.021104,
            -0.005621, -0.00677, -0.008219, -0.007427, 0.001911, -0.001231, -0.007413, 0.000486, -0.006039, -0.014698, -0.00716, 0.006509,
            0.013775, 0.014185, 0.008203, 0.060246, 0.069787, 0.072833, 0.009861, 0.00487, 0.001194, -0.00366, 0.003251, 0.008015,
            0.003696, -0.00368, -0.008851, 0.014924, 0.006196, 0.005282, -0.00674, -0.004319, -0.006729, 0.020635, 0.015163, 0.012385,
            -0.032623, -0.006105, 0.010436, -0.058988, -0.030162, -0.037961, -0.035614, -0.021929, -0.011062, -0.023412, -0.011305, -0.005054,
            -0.002716, -0.005184, -0.004084, 0.014591, 0.015294, 0.014045, 0.00831, 0.002466, -0.003225, 0.005176, 0.001119, 0.000695,
            -0.021569, -0.030886, -0.044732, 0.007517, 0.003891, 0.000551, -0.006793, 0.004059, 0.010184, -0.086481, -0.082033, -0.083414,
            0.004192, 0.000762, -0.008658, 0.01097, 0.009002, 0.007384, 0.004042, -0.006732, -0.011031, 0.012164, 0.006401, 0.007483,
            0.029252, 0.01399, 0.011128, 0.048452, 0.034648, 0.016269, 0.024104, 0.012647, 0.011754, -0.013216, -0.020192, -0.019752,
            -0.010799, -0.008535, -0.005467, 0.005823, 0.001403, 0.00189, 0.052393, 0.044771, 0.032777, 0.007576, -0.00808, -0.012453,
            0.00983, 0.004244, 0.001213, -0.025867, -0.013169, -0.010636, 0.008494, 0.003135, 0.00079, 0.003969, -0.002625, -0.010204,
            0.006509, 0.008272, 0.020819, -0.004943, -0.013424, -0.015351, 0.005541, 0.009136, -0.003666, -0.0143, -0.015864, -0.016853,
            0.00265, 0.028393, 0.014125, -0.027661, -0.045422, -0.064995, 0.00922, 0.015522, 0.010574, -0.002236, 0.002915, 0.004557,
            -0.020269, -0.008212, -0.000532, 0.019294, 0.003655, -0.002809, 0.007116, -0.002784, 1.7e-05, 0.057277, 0.07327, 0.074401,
            -0.002616, -0.001696, -0.000498, 0.007248, 0.009793, 0.022829, -0.00259, -0.005601, -0.000436, -0.007681, 0.003893, -0.004119,
            -0.057392, -0.045545, -0.02529, 0.045188, 0.047985, 0.054059, 0.000937, -0.008861, -0.038406, -0.010192, -0.008036, -0.005385,
            -0.030222, -0.027498, -0.030765, -0.008359, 0.013247, 0.010918, 0.004102, 0.002093, 0.006934, 0.039461, 0.027339, 0.008284,
            -0.075747, -0.07634, -0.071625, 0.002692, 0.005096, -0.002247, -0.002453, -0.002785, -0.010483, 0.012265, 0.005481, 0.001729,
            0.017755, 0.008655, 0.003532, 0.05556, 0.049128, 0.044137, -0.025861, -0.023798, -0.018815, -0.014876, -0.01077, -0.010713,
            -0.017315, -0.012599, -0.008661, -0.008461, -0.00621, -0.007744, -0.040175, -0.042255, -0.048119, -0.019355, -0.021055, -0.021919,
        ]
        let bias: [Float] = [-0.347892, -0.363814, -0.370287]
        let rgb = matmul(frames.asType(.float32), MLXArray(factors, [128, 3])) + MLXArray(bias)
        return (clip((rgb + 1) / 2, min: 0, max: 1) * 255).round().asType(.uint8)
    }

    static let flux1Factors: [Float] = [-0.0346, 0.0244, 0.0681, 0.0034, 0.021, 0.0687, 0.0275, -0.0668, -0.0433, -0.0174, 0.016, 0.0617, 0.0859, 0.0721, 0.0329, 0.0004, 0.0383, 0.0115, 0.0405, 0.0861, 0.0915, -0.0236, -0.0185, -0.0259, -0.0245, 0.025, 0.118, 0.1008, 0.0755, -0.0421, -0.0515, 0.0201, 0.0011, 0.0428, -0.0012, -0.0036, 0.0817, 0.0765, 0.0749, -0.1264, -0.0522, -0.1103, -0.028, -0.0881, -0.0499, -0.1262, -0.0982, -0.0778]  // 16 x 3
    static let flux1Bias: [Float] = [-0.0329, -0.0718, -0.0851]
    static let flux2Factors: [Float] = [0.0058, 0.0113, 0.0073, 0.0495, 0.0443, 0.0836, -0.0099, 0.0096, 0.0644, 0.2144, 0.3009, 0.3652, 0.0166, -0.0039, -0.0054, 0.0157, 0.0103, -0.016, -0.0398, 0.0902, -0.0235, -0.0052, 0.0095, 0.0109, -0.3527, -0.2712, -0.1666, -0.0301, -0.0356, -0.018, -0.0107, 0.0078, 0.0013, 0.0746, 0.009, -0.0941, 0.0156, 0.0169, 0.007, -0.0034, -0.004, -0.0114, 0.0032, 0.0181, 0.008, -0.0939, -0.0008, 0.0186, 0.0018, 0.0043, 0.0104, 0.0284, 0.0056, -0.0127, -0.0024, -0.0022, -0.003, 0.1207, -0.0026, 0.0065, 0.0128, 0.0101, 0.0142, 0.0137, -0.0072, -0.0007, 0.0095, 0.0092, -0.0059, 0, -0.0077, -0.0049, -0.0465, -0.0204, -0.0312, 0.0095, 0.0012, -0.0066, 0.029, -0.0034, 0.0025, 0.022, 0.0169, -0.0048, -0.0332, -0.0457, -0.0468, -0.0085, 0.0389, 0.0609, -0.0076, 0.0003, -0.0043, -0.0111, -0.046, -0.0614]  // 32 x 3
    static let flux2Bias: [Float] = [-0.0329, -0.0718, -0.0851]
    static let qwen21Factors: [Float] = [-0.0158, -0.0115, -0.0174, 0.003, 0.012, 0.0027, 0.0637, 0.047, -0.0127, 0.036, 0.0661, -0.003, 0.0159, 0.0181, 0.0082, 0.0132, 0.0326, 0.0169, 0.0191, 0.0261, 0.0136, -0.0146, -0.0276, -0.0361, 0.0187, -0.0024, -0.0072, -0.1059, -0.009, 0.035, -0.0195, -0.0226, -0.0138, -0.0295, 0.0024, -0.0215, 0.0191, -0.0393, -0.0001, -0.0144, -0.0166, -0.0272, 0.0389, 0.043, 0.0445, -0.0153, -0.0336, 0.0031, 0.0339, 0.0122, 0.022, -0.0136, -0.0078, -0.012, -0.034, -0.0282, -0.0245, -0.0133, -0.0176, -0.0133, 0.0109, -0.0087, 0.0096, -0.001, 0.0044, 0.0016, 0.0301, 0.0053, 0.0361, -0.0281, -0.0205, -0.0032, -0.0725, 0.0002, 0.016, -0.0036, 0.0158, 0.0807, 0.0087, 0.004, -0.0053, -0.026, 0.0183, -0.0077, -0.0039, -0.0035, -0.0107, -0.0026, 0.0172, 0.0237, 0.0088, 0.0078, 0.0078, -0.0087, -0.031, -0.0122, -0.0027, 0.0018, 0.0094, -0.0064, 0.0292, -0.0256, 0.0594, 0.1049, 0.118, 0.0103, -0.0103, -0.0026, -0.0091, 0.0025, -0.0015, 0.0178, 0.0243, 0.0292, -0.0063, -0.0012, 0.0202, 0.0452, 0.0246, 0.0143, 0.0149, 0.027, 0.0052, 0.1484, 0.0801, 0.0804, -0.012, 0.004, 0.001, 0.0181, 0.0051, -0.0021, 0.0132, 0.005, 0.0019, 0.0291, 0.002, 0.0092, 0.0066, -0.041, -0.1314, -0.1153, -0.0629, -0.0802, 0.0258, 0.0378, 0.0298, 0.0375, 0.1139, 0.0468, -0.0142, -0.0126, -0.0276, 0.0339, 0.0153, 0.0138, 0.0346, 0.0211, 0.0267, 0.0369, -0.0431, -0.0993, -0.0052, -0.0092, 0.0056, -0.0279, 0.041, -0.0357, 0.0036, 0.0017, -0.0083, -0.0441, -0.0367, -0.0454, -0.0001, -0.0092, -0.0001, -0.0222, -0.0183, -0.0051, 0.0039, 0.0053, -0.0184, -0.0094, -0.0075, -0.0143, -0.0066, -0.0088, -0.0063, 0.022, 0.0074, 0.01]  // 64 x 3
    static let qwen21Bias: [Float] = [-0.1228, -0.1869, -0.3083]
    static let minimaxH3Factors: [Float] = [-0.018555, 0.024344, -0.017536, 0.150164, 0.137244, 0.129221, 0.027367, -0.050369, -0.208606, -0.000793, -0.164622, -0.323161, -0.048556, 0.013970, -0.074286, 0.011740, 0.014172, -0.006906, 0.061517, 0.061212, 0.110025, 0.035321, 0.086879, 0.110059, -0.017426, 0.002997, 0.035356, 0.531539, 0.548819, 0.624404, -0.024968, -0.040234, -0.034302, -0.032549, -0.029096, -0.017221, 0.022609, 0.020286, 0.050661, -0.084001, -0.038131, -0.020805, -0.018830, 0.010412, 0.061120, 0.020777, 0.011196, -0.030994, -0.008390, -0.012201, -0.025687, -0.013281, -0.002924, 0.006331, 0.000260, 0.001833, -0.011038, 0.105471, 0.100482, 0.132106, 0.016529, 0.015213, 0.009999, -0.014015, -0.017438, -0.019134, -0.033787, -0.009984, -0.019725, 0.004224, 0.017284, 0.027196]  // 24 x 3
    static let minimaxH3Bias: [Float] = [0.057426, -0.022078, -0.071449]
    static let wan21Factors: [Float] = [-0.1299, -0.1692, 0.2932, 0.0671, 0.0406, 0.0442, 0.3568, 0.2548, 0.1747, 0.0372, 0.2344, 0.142, 0.0313, 0.0189, -0.0328, 0.0296, -0.0956, -0.0665, -0.3477, -0.4059, -0.2925, 0.0166, 0.1902, 0.1975, -0.0412, 0.0267, -0.1364, -0.1293, 0.074, 0.1636, 0.068, 0.3019, 0.1128, 0.0032, 0.0581, 0.0639, -0.1251, 0.0927, 0.1699, 0.006, -0.0633, 0.0005, 0.3477, 0.2275, 0.295, 0.1984, 0.0913, 0.1861]  // 16 x 3
    static let wan21Bias: [Float] = [-0.1835, -0.0868, -0.336]

    /// x0 [1, C, h, w] in model latent space -> uint8 [H, W, 3] (ComfyUI Latent2RGBPreviewer).
    public static func rgb(_ x0: MLXArray, family: String) -> MLXArray? {
        var x = x0[0].asType(.float32)  // [C, h, w]
        let factors: [Float], bias: [Float]
        switch family {
        case "zimage": factors = flux1Factors; bias = flux1Bias
        case "qwen21": factors = qwen21Factors; bias = qwen21Bias
        case "krea2": factors = wan21Factors; bias = wan21Bias
        case "minimax_h3": factors = minimaxH3Factors; bias = minimaxH3Bias
        case "moss-image", "flux2", "flux3":
            factors = flux2Factors; bias = flux2Bias
            let h = x.dim(1), w = x.dim(2)
            x = x.reshaped(32, 2, 2, h, w).transposed(0, 3, 1, 4, 2).reshaped(32, h * 2, w * 2)
        default: return nil
        }
        let c = factors.count / 3
        guard x.dim(0) == c else { return nil }
        let rgb = matmul(x.transposed(1, 2, 0), MLXArray(factors, [c, 3])) + MLXArray(bias)
        return (clip((rgb + 1) / 2, min: 0, max: 1) * 255).round().asType(.uint8)
    }
}

public extension FlowImageModel {
    func encodeImages(_ images: SDXLImages) throws -> MLXArray {
        throw SDXLError.unsupported("\(displayName): this model has no built-in VAE. Connect VAELoader.")
    }
    func encodePixels(_ pixels: MLXArray) throws -> MLXArray {
        throw SDXLError.unsupported("\(displayName): this model has no built-in VAE. Connect VAELoader.")
    }
    func prepareForSampling() throws {}
    func setSigmaSchedule(_ sigmas: [Float]) {}
    func checkSampling() throws {}
    func finishSampling() {}
    func latentIn(_ latent: MLXArray) -> MLXArray { latent }
    func latentOut(_ latent: MLXArray) -> MLXArray { latent }
    var supportsReferences: Bool { false }
    func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, references: [MLXArray], skipLayers: Set<Int>) -> MLXArray {
        velocity(x, sigma: sigma, context: context, skipLayers: skipLayers)
    }
    func velocity(_ x: MLXArray, sigma: Float, context: MLXArray) -> MLXArray { velocity(x, sigma: sigma, context: context, skipLayers: []) }
}

/// Discrete-flow time shift (ComfyUI time_snr_shift): sigma(t) = s·t / (1 + (s − 1)·t).
/// Latent space of a flow family (MOSS and FLUX.2 share the FLUX.2 VAE latents).
public func flowLatentSpace(_ family: String) -> String {
    switch family {
    case "moss-image", "flux2", "flux3", "ideogram4": return "flux2"
    default: return family
    }
}

public func timeSNRShift(_ shift: Double, _ t: Double) -> Double { shift * t / (1 + (shift - 1) * t) }

/// Per-sampling options from the graph: shift override and Skip Layer Guidance.
public struct FlowGuidance {
    public var shift: Double?
    /// ModelSamplingFlux: exp(mu) on a 10000-step table (takes precedence over `shift`)
    public var fluxShift: Double?
    public var skipLayers: Set<Int> = []
    /// Differential Diffusion strength (nil = off)
    public var differential: Double?
    /// ComfyUI CFGNorm (strength, pre_cfg)
    public var cfgNorm: (strength: Double, pre: Bool)?
    public var skipStartPercent: Double = 0.01
    public var skipEndPercent: Double = 0.15
    /// ControlNets of this model (Z-Image, Qwen Image 2.1)
    public var controls: [FlowControl] = []
    public init() {}

    public func sigmas(_ model: FlowImageModel, _ scheduler: String, steps: Int) throws -> [Float] {
        if scheduler == MiniMaxH3Model.nativeScheduler {
            guard let h3 = model as? MiniMaxH3Model else {
                throw SDXLError.unsupported("The minimax_h3 scheduler requires MiniMax H3 Image.")
            }
            return try h3.sigmas(scheduler, steps: steps, shift: nil)
        }
        if let f = fluxShift { return try FlowSampler.comfyCurve(scheduler, steps: steps, timesteps: 10000) { timeSNRShift(f, $0) } }
        return try model.sigmas(scheduler, steps: steps, shift: shift)
    }

    /// The native H3 grid already has one entry for every distilled step. It must not be
    /// extended and shortened by the usual DPM2 / UniPC scheduler adjustment.
    public func kSamplerSigmas(_ model: FlowImageModel, sampler: String, scheduler: String, steps: Int) throws -> [Float] {
        if scheduler == MiniMaxH3Model.nativeScheduler { return try sigmas(model, scheduler, steps: steps) }
        return try SamplerCatalog.kSamplerCurve(sampler, steps: steps) { try sigmas(model, scheduler, steps: $0) }
    }

    public func percentToSigma(_ model: FlowImageModel, _ percent: Double) -> Float {
        if let f = fluxShift {
            if percent <= 0 { return 1 }
            if percent >= 1 { return 0 }
            return Float(timeSNRShift(f, 1 - percent))
        }
        return model.percentToSigma(percent, shift: shift)
    }
}

/// A VAE of one flow family (from VAELoader or a model package).
public protocol FlowVAE: AnyObject {
    var family: String { get }
    func decodeLatent(_ latent: MLXArray, tileAbovePixels: Int) throws -> SDXLImages
    /// uint8 images -> latents [B, C, H/f, W/f] in model space (cropped to a multiple of 16 like ComfyUI crops to the VAE grid).
    func encodeImages(_ images: SDXLImages) throws -> MLXArray
    /// One float image [1, H, W, 3] in [-1, 1] whose size fits the VAE
    func encodePixels(_ pixels: MLXArray) throws -> MLXArray
}

/// uint8 [1, H, W, 3] -> [-1, 1] FP32, centre-cropped to a multiple of `multiple`.
func vaeInput(_ images: SDXLImages, index b: Int, multiple: Int = 16) -> MLXArray {
    let w = images.width / multiple * multiple, h = images.height / multiple * multiple
    let x0 = (images.width - w) / 2, y0 = (images.height - h) / 2
    return images.pixels[b ..< b + 1, y0 ..< y0 + h, x0 ..< x0 + w].asType(.float32) / 127.5 - 1
}

public final class StandaloneFlowVAE: FlowVAE {
    public let family: String
    let decodeOne: (MLXArray, Int) throws -> SDXLImages
    let encodeOne: (MLXArray) throws -> MLXArray

    init(family: String, decodeOne: @escaping (MLXArray, Int) throws -> SDXLImages, encodeOne: @escaping (MLXArray) throws -> MLXArray) {
        self.family = family
        self.decodeOne = decodeOne
        self.encodeOne = encodeOne
    }

    public func encodePixels(_ pixels: MLXArray) throws -> MLXArray { try encodeOne(pixels) }

    public func encodeImages(_ images: SDXLImages) throws -> MLXArray {
        var outs: [MLXArray] = []
        for b in 0 ..< images.count {
            let z = try encodeOne(vaeInput(images, index: b))
            eval(z)
            outs.append(z)
            Memory.clearCache()
        }
        return concatenated(outs, axis: 0)
    }

    public func decodeLatent(_ latent: MLXArray, tileAbovePixels: Int) throws -> SDXLImages {
        var images: [SDXLImages] = []
        for b in 0 ..< latent.dim(0) {
            images.append(try decodeOne(latent[b ..< b + 1], tileAbovePixels))
            Memory.clearCache()
        }
        return .joined(images)
    }

    /// Detects the VAE family from the file (FLUX.1 = Z-Image, FLUX.2 small = MOSS, Qwen Image 2.1).
    public static func load(_ url: URL) throws -> StandaloneFlowVAE {
        if MiniMaxH3VAE.isMiniMaxH3(url) {
            let v = try MiniMaxH3VAE(url: url)
            return StandaloneFlowVAE(family: "minimax_h3", decodeOne: { lat, _ in try v.decode(lat) }, encodeOne: { _ in
                throw SDXLError.unsupported("MiniMax H3: VAE Encode is unavailable in Swift.")
            })
        }
        let header = safetensorsHeader(url) ?? ""
        if header.contains("decoder.upsamples.") && header.contains("[1152,64,1,3,3]") {
            let v = try Qwen21VAE(url: url)
            return StandaloneFlowVAE(family: "qwen21", decodeOne: { lat, _ in v.decode(lat) }, encodeOne: { try v.encode($0) })
        }
        if WanImageVAE.isWanImageVAE(url) {
            let v = try WanImageVAE(url: url)
            return StandaloneFlowVAE(family: "krea2", decodeOne: { lat, _ in v.decode(lat) }, encodeOne: { try v.encode($0) })
        }
        if header.contains("bn.running_mean") {
            let v = try Flux2SmallVAE(url: url)
            return StandaloneFlowVAE(family: "moss-image", decodeOne: { lat, _ in v.decode(lat) }, encodeOne: { try v.encode($0) })
        }
        if header.contains("decoder.conv_in.weight") && header.contains("decoder.up.") {
            let v = try FluxVAE(url: url)
            return StandaloneFlowVAE(family: "zimage", decodeOne: { lat, tile in v.decode(lat, tileAbovePixels: tile) },
                                     encodeOne: { try v.encode($0) })
        }
        throw SDXLError.unsupported("Unrecognized VAE for MOSS, Qwen 2.1, Z-Image, FLUX.2 or Krea 2: \(url.lastPathComponent)")
    }
}

public enum FlowSampler {
    public static let schedulers = ["simple", "normal", "sgm_uniform"] + Schedules.shared

    /// Text to image with flow Euler and CFG (velocity space). Noise = torch CPU randn like ComfyUI.
    public static func sample(_ model: FlowImageModel, positive: MLXArray, negative: MLXArray?, width: Int, height: Int,
                              batch: Int, options o: SampleOptions, guidance: FlowGuidance = FlowGuidance(),
                              positiveRefs: [MLXArray] = [], negativeRefs: [MLXArray] = [],
                              progress: (Int, Int) -> Bool, preview: ((MLXArray) -> Void)? = nil,
                              source: MLXArray? = nil, mask: MLXArray? = nil,
                              sigmasOverride: [Float]? = nil, addNoise: Bool = true,
                              onSigma: ((Float) -> Void)? = nil) throws -> MLXArray {
        let f = model.latentFactor
        guard width % 16 == 0, height % 16 == 0 else {
            throw SDXLError.unsupported("\(model.displayName): width and height must be divisible by 16.")
        }
        guard SamplerCatalog.samplers.contains(o.sampler) else {
            throw SDXLError.unsupported("Unsupported sampler \(o.sampler) in Swift. Choose from \(SamplerCatalog.samplers.joined(separator: ", "))).")
        }
        guard o.denoise > 0 else { return source ?? MLXArray.zeros([batch, model.latentChannels, height / f, width / f]) }
        if !(positiveRefs.isEmpty && negativeRefs.isEmpty) && !model.supportsReferences {
            throw SDXLError.unsupported("\(model.displayName): this model does not support reference images (ReferenceLatent) in Swift.")
        }
        Memory.cacheLimit = model.policy.cacheLimit
        if model.policy.unloadTextEncoders || model.policy.releaseTextEncoderForSampling { model.releaseTextEncoder() }
        var runs: [FlowControlRun] = []
        for c in guidance.controls {
            guard c.net.family == model.family, model is FlowControllable else {
                throw SDXLError.unsupported("\(c.net.url.lastPathComponent) is incompatible with \(model.displayName).")
            }
            runs.append(try c.run(width: width, height: height) { guidance.percentToSigma(model, $0) })
        }
        (model as? FlowControllable)?.controlRuns = runs
        defer { (model as? FlowControllable)?.controlRuns = []; (model as? FlowBatchAware)?.batchIndex = 0 }
        try model.prepareForSampling()
        defer { model.finishSampling() }
        try (model as? Flux3Model)?.prepareEdit(positive: positiveRefs, negative: negativeRefs)
        // denoise < 1: ComfyUI computes steps/denoise sigmas and keeps the last steps+1
        var curve: [Float]
        if let sigmasOverride {
            curve = sigmasOverride
        } else {
            let fullSteps = o.denoise < 0.9999 ? Int(Double(o.steps) / o.denoise) : o.steps
            curve = try guidance.kSamplerSigmas(model, sampler: o.sampler, scheduler: o.scheduler, steps: fullSteps)
            if o.denoise < 0.9999 { curve = Array(curve.suffix(o.steps + 1)) }
        }
        let baseCurve = curve.map(Double.init)
        if let mask = o.upscaleMask { curve = mask.refinedCurve(curve) }
        model.setSigmaSchedule(curve)
        let skipHigh = guidance.percentToSigma(model, guidance.skipStartPercent)
        let skipLow = guidance.percentToSigma(model, guidance.skipEndPercent)
        let noise = addNoise ? TorchRandom.randn([batch, model.latentChannels, height / f, width / f], seed: o.seed)
            : MLXArray.zeros([batch, model.latentChannels, height / f, width / f])
        let wantsUncond = SamplerCatalog.needsUncond(o.sampler) && negative != nil
        let useCFG = abs(o.cfg - 1) > 1e-6 || wantsUncond
        // "exponential" with 2 steps gives the highest and lowest sigma of the model's table
        let ends = try guidance.sigmas(model, "exponential", steps: 2)
        if useCFG && negative == nil { throw SDXLError.unsupported("CFG requires a negative prompt.") }
        let pos = positive.asType(.bfloat16), neg = negative?.asType(.bfloat16)
        MLXRandom.seed(o.seed)
        let steps = curve.count - 1
        let scheduled = model as? ScheduledFlowModel
        let schedule = curve.count == baseCurve.count ? baseCurve : curve.map(Double.init)
        var outs: [MLXArray] = []
        for b in 0 ..< batch {
            (model as? FlowBatchAware)?.batchIndex = b
            // ComfyUI: latent mask [B, 1, h, w] (1 = repaint), bilinear to the latent size
            let upscale = o.upscaleMask?.image(b, channelFirst: true)
            var latentMask: MLXArray?
            if let mask {
                var m = mask.asType(.float32)
                if m.ndim == 2 { m = m.expandedDimensions(axis: 0) }
                let i = b % m.dim(0)
                latentMask = MaskOps.bilinear(m[i ..< i + 1], height: height / f, width: width / f).reshaped(1, 1, height / f, width / f)
            }
            // AnyPaint and FLUX 3 pair reference batches with output samples.
            func own(_ refs: [MLXArray]) -> [MLXArray] {
                (model is MossModel || model is Flux3Model) ? refs.map { r in r.dim(0) > 1 ? r[b % r.dim(0) ..< b % r.dim(0) + 1] : r } : refs
            }
            let posRefs = own(positiveRefs), negRefs = own(negativeRefs)
            let n0 = noise[b ..< b + 1]
            let src = source.map { model.latentIn($0.dim(0) > b ? $0[b ..< b + 1] : $0[0 ..< 1]) }
            // CONST noise_scaling: σ·noise + (1 − σ)·latent
            let s0 = curve[0]
            let start = src.map { s0 * n0 + (1 - s0) * $0 } ?? s0 * n0
            // CONST model: x0 = x − σ·v; CFG on x0 equals CFG on v
            var lastUncond: MLXArray?
            let samplerModel = SamplerModel(
                flow: true, firstSigmaForSNR: Double(guidance.percentToSigma(model, 1e-4)), sigmaMin: Double(ends[1]), sigmaMax: Double(ends[0]),
                percentToSigma: { Double(guidance.percentToSigma(model, $0)) }, uncond: { lastUncond })
            // Count completed outer steps, not denoiser evaluations. Predictors,
            // correctors and both CFG branches share one strength. Each image restarts at 0.
            var stepIndex = 0
            let x = try runSampler(
                o.sampler, x: start, sigmas: schedule,
                denoise: { xIn, sd in
                    // A non-throwing model can short-circuit a cancelled pass with its
                    // input. Never run CFG, publish a preview or cache that result.
                    if RunCancellation.requested { return xIn }
                    onSigma?(Float(sd))
                    if let scheduled, scheduled.loraTimeline.update(step: stepIndex, steps: steps) {
                        scheduled.invalidateLoRACaches()
                    }
                    var x = xIn
                    // Differential Diffusion: per-step binary mask (flow timestep = sigma)
                    var latentMask = latentMask
                    if let upscale {
                        latentMask = UpscaleDenoise.active(upscale, sigma: sd, curve: baseCurve)
                    } else if let m = latentMask, let strength = guidance.differential {
                        let from = Double(curve[0]), to = max(Double(curve.last ?? 0), 1e-4)
                        if from > to {
                            // blurred masks end up a rounding error below 1 inside: without the tolerance the first step would be lost
                            let binary = (m .>= Float((sd - to) / (from - to) - 1e-3)).asType(.float32)
                            latentMask = strength < 1 ? Float(strength) * binary + Float(1 - strength) * m : binary
                        }
                    }
                    // KSamplerX0Inpaint: keep the known region on the noise level of this step
                    if let m = latentMask, let src {
                        x = x * m + (Float(sd) * n0 + (1 - Float(sd)) * src) * (1 - m)
                    }
                    let s = Float(sd)
                    (model as? FlowBranchAware)?.negativeBranch = false
                    var v = model.velocity(x, sigma: s, context: pos, references: posRefs, skipLayers: [])
                    if RunCancellation.requested { return xIn }
                    let vCond = v
                    if useCFG, let neg {
                        eval(v)
                        if RunCancellation.requested { return xIn }
                        let skip = !guidance.skipLayers.isEmpty && s >= skipLow && s <= skipHigh ? guidance.skipLayers : []
                        (model as? FlowBranchAware)?.negativeBranch = true
                        let u = model.velocity(x, sigma: s, context: neg, references: negRefs, skipLayers: skip)
                        if RunCancellation.requested { return xIn }
                        v = u + o.cfg * (v - u)
                        if wantsUncond {
                            let den = x - s * u
                            lastUncond = den
                            if let m = latentMask, let src { lastUncond = den * m + src * (1 - m) }
                        }
                    }
                    if let cn = guidance.cfgNorm, s > 0 {
                        func norm(_ a: MLXArray) -> MLXArray { sqrt((a * a).sum(axis: 1, keepDims: true)) }
                        let st = Float(cn.strength)
                        if cn.pre {
                            // rescale the combined noise to the norm of the conditional one (no clamp)
                            let comb = s * v, cn0 = norm(s * vCond), cb = norm(comb)
                            var r = comb * MLX.where(cb .> 0, cn0 / maximum(cb, 1e-12), MLXArray(Float(1)))
                            if st != 1 { r = st * r + (1 - st) * comb }
                            v = r / s
                        } else {
                            // post-CFG on x0: attenuate to the conditional prediction's norm
                            let den = x - s * v, condDen = x - s * vCond
                            let scale = clip(norm(condDen) / (norm(den) + 1e-8), min: 0, max: 1)
                            v = (x - den * scale * st) / s
                        }
                    }
                    let den = x - s * v
                    if let m = latentMask, let src { return den * m + src * (1 - m) }
                    return den
                },
                noise: { MLXRandom.normal(noise[0 ..< 1].shape) },
                step: { i, den in
                    stepIndex = min(i + 1, steps - 1)
                    try RunCancellation.check()
                    try model.checkSampling()
                    preview?(model.latentOut(den))
                    if !progress(b * steps + i + 1, batch * steps) { throw SDXLError.interrupted }
                },
                model: samplerModel)
            // CONST inverse_noise_scaling: a curve that stops early (leftover noise) returns x / (1 − σ_last)
            let last = curve.last ?? 0
            outs.append(model.latentOut(last > 0 && last < 1 ? x / (1 - last) : x))
        }
        return concatenated(outs, axis: 0)
    }

    /// ComfyUI schedulers on a flow sigma table (sigma(t) for t = i/n, i = 1...n; timestep(sigma) = sigma).
    public static func comfyCurve(_ scheduler: String, steps: Int, timesteps n: Int, sigma: (Double) -> Double) throws -> [Float] {
        guard steps >= 1 else { throw SDXLError.unsupported("At least one step is required.") }
        switch scheduler {
        case "simple":
            let table = (1 ... n).map { sigma(Double($0) / Double(n)) }
            let ss = Double(n) / Double(steps)
            return (0 ..< steps).map { Float(table[n - 1 - Int(Double($0) * ss)]) } + [0]
        case "normal", "sgm_uniform":
            let start = sigma(1), end = sigma(1 / Double(n))
            let count = scheduler == "sgm_uniform" ? steps + 1 : steps
            var ts = (0 ..< count).map { start + (end - start) * Double($0) / Double(max(count - 1, 1)) }
            if scheduler == "sgm_uniform" { ts.removeLast() }
            return ts.map { Float(sigma($0)) } + [0]
        default:
            let table = (1 ... n).map { sigma(Double($0) / Double(n)) }
            if let s = Schedules.curve(scheduler, steps: steps, table: table) { return s.map { Float($0) } }
            throw SDXLError.unsupported("Unsupported scheduler \(scheduler) in Swift.")
        }
    }
}

// MARK: - Qwen Image 2.1

public final class Qwen21Model: FlowImageModel, ScheduledFlowModel, Qwen21ReferenceEncoding, FlowControllable {
    public var controlRuns: [FlowControlRun] = []
    public var batchIndex = 0
    private func controls(_ sigma: Float) -> [(net: Qwen21ControlNet, condition: MLXArray, strength: Float)] {
        controlRuns.filter { $0.active(sigma) && $0.strength != 0 }.compactMap { r in
            (r.net as? Qwen21ControlNet).map { (net: $0, condition: r.one(batchIndex), strength: r.strength) }
        }
    }
    public let family = "qwen21"
    public let displayName = "Qwen Image 2.1"
    public var policy: MemoryPolicy = .balanced
    public let latentChannels = 64
    public let latentFactor = 16
    public let defaultScheduler = "simple"
    public static let schedulers = FlowSampler.schedulers
    public let transformerURL: URL, textEncoderURL: URL?, vaeURL: URL?, tokenizerDir: URL
    public let mergedSpeedPatch: String?
    private let transformer: Qwen21Transformer
    private var textEncoder: Qwen21TextEncoder?
    private var vae: Qwen21VAE?

    public init(transformer: URL, textEncoder: URL?, vae: URL?, tokenizerDir: URL) throws {
        for u in [transformer, textEncoder, vae].compactMap({ $0 }) where !FileManager.default.fileExists(atPath: u.path) {
            throw SDXLError.missingFile(u.path)
        }
        transformerURL = transformer; textEncoderURL = textEncoder; vaeURL = vae; self.tokenizerDir = tokenizerDir
        mergedSpeedPatch = transformer.pathExtension.lowercased() == "safetensors"
            ? (try? BlockStream(url: transformer))?.metadata["comfys_qwen21_patch"] : nil
        self.transformer = try Qwen21Transformer(url: transformer)
    }

    public func encodeText(_ text: String) throws -> MLXArray {
        guard let textEncoderURL else { throw SDXLError.unsupported("Model loaded without a text encoder. Connect CLIPLoader.") }
        if textEncoder == nil { textEncoder = try Qwen21TextEncoder(weights: textEncoderURL, tokenizerDir: tokenizerDir) }
        let c = textEncoder!.encode(text)
        eval(c)
        return c
    }

    public func encodeReferences(_ prompts: [String], images: [MLXArray], latents: Bool) throws -> [(context: MLXArray, slots: [Int])] {
        guard let textEncoderURL else { throw SDXLError.unsupported("Model loaded without a text encoder. Connect CLIPLoader.") }
        return try Qwen21TextEncoder.encodeReferences(prompts, images: images, latents: latents, weights: textEncoderURL) {
            if textEncoder == nil { textEncoder = try Qwen21TextEncoder(weights: textEncoderURL, tokenizerDir: tokenizerDir) }
            return textEncoder!
        }
    }

    public func releaseTextEncoder() {
        textEncoder = nil
        Memory.clearCache()
    }

    /// Comfy ModelSamplingFlux with shift 0.69 (10000 timesteps).
    /// Comfy ModelSamplingFlux with shift 0.69 (10000 timesteps); a shift override switches to discrete flow like
    /// ModelSamplingAuraFlow does.
    public func sigmas(_ scheduler: String, steps: Int, shift: Double?) throws -> [Float] {
        if let shift { return try FlowSampler.comfyCurve(scheduler, steps: steps, timesteps: 1000) { timeSNRShift(shift, $0) } }
        let mu = exp(0.69)
        return try FlowSampler.comfyCurve(scheduler, steps: steps, timesteps: 10000) { t in mu / (mu + (1 / t - 1)) }
    }

    private(set) var loraTimeline = FlowLoRATimeline()
    private var loraSpecs: [LoRASpec] = []

    private var loraResult = (applied: 0, unmatched: 0)

    public func setLoRAs(_ specs: [LoRASpec]) throws -> (applied: Int, unmatched: Int) {
        if specs == loraSpecs { return loraResult }
        let timeline = FlowLoRATimeline()
        var norms: [String: [FlowNormDelta]] = [:]
        let data = try timeline.readAll(specs, peftMetadata: true) { [transformer] name, delta in
            guard name == "txt_in.text_norm" || name.hasSuffix(".attn.norm_q") || name.hasSuffix(".attn.norm_k") else { return }
            guard let base = transformer.w[name + ".weight"], base.ndim == 1, delta.vector.shape == base.shape,
                  delta.vector.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite) else {
                throw SDXLError.unsupported("Invalid Qwen Image 2.1 LoRA correction: \(name).diff")
            }
            norms[name, default: []].append(delta)
        }
        loraResult = transformer.setLoRAs(data, norms: norms)
        loraTimeline = timeline
        loraSpecs = specs
        prefixCaches = []
        return loraResult
    }

    public func percentToSigma(_ percent: Double, shift: Double?) -> Float {
        if percent <= 0 { return 1 }
        if percent >= 1 { return 0 }
        if let shift { return Float(timeSNRShift(shift, 1 - percent)) }
        let mu = exp(0.69), t = 1 - percent
        return Float(mu / (mu + (1 / t - 1)))
    }

    public func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, skipLayers: Set<Int>) -> MLXArray {
        transformer(x, sigma: sigma, context: context, skipLayers: skipLayers, controls: controls(sigma))
    }

    // Reference editing: where the reference latents sit in the text (set per run from the conditioning)
    public var referenceSlots: [Int] = []
    public var supportsReferences: Bool { true }
    private var prefixCaches: [Qwen21PrefixCache] = []

    func invalidateLoRACaches() { prefixCaches = [] }
    public func prepareForSampling() throws { prefixCaches = [] }

    public func finishSampling() {
        guard !prefixCaches.isEmpty else { return }
        prefixCaches = []
        Memory.clearCache()
    }

    public func velocity(_ x: MLXArray, sigma: Float, context: MLXArray, references: [MLXArray], skipLayers: Set<Int>) -> MLXArray {
        guard !references.isEmpty else { return velocity(x, sigma: sigma, context: context, skipLayers: skipLayers) }
        let controls = controls(sigma)
        if !controls.isEmpty {
            return transformer.edit(x, sigma: sigma, context: context, references: references, slots: referenceSlots,
                                    cache: Qwen21PrefixCache(context: context, skip: skipLayers, keeps: false), controls: controls)
        }
        let cache: Qwen21PrefixCache
        if let c = prefixCaches.first(where: { $0.context === context && $0.skip == skipLayers }) { cache = c } else {
            cache = Qwen21PrefixCache(context: context, skip: skipLayers)
            prefixCaches.append(cache)
        }
        return transformer.edit(x, sigma: sigma, context: context, references: references, slots: referenceSlots, cache: cache)
    }

    public func encodePixels(_ pixels: MLXArray) throws -> MLXArray {
        guard let vaeURL else { throw SDXLError.unsupported("Model loaded without a VAE. Connect VAELoader.") }
        if vae == nil { vae = try Qwen21VAE(url: vaeURL) }
        return try vae!.encode(pixels)
    }

    public func encodeImages(_ images: SDXLImages) throws -> MLXArray {
        guard let vaeURL else { throw SDXLError.unsupported("Model loaded without a VAE. Connect VAELoader.") }
        if vae == nil { vae = try Qwen21VAE(url: vaeURL) }
        return try concatenated((0 ..< images.count).map { try vae!.encode(vaeInput(images, index: $0)) }, axis: 0)
    }

    public func decode(_ latent: MLXArray) throws -> SDXLImages {
        guard let vaeURL else { throw SDXLError.unsupported("Model loaded without a VAE. Connect VAELoader.") }
        if vae == nil { vae = try Qwen21VAE(url: vaeURL) }
        var images: [SDXLImages] = []
        for b in 0 ..< latent.dim(0) {
            images.append(vae!.decode(latent[b ..< b + 1]))
            Memory.clearCache()
        }
        return .joined(images)
    }
}

/// A text encoder loaded on its own (SDMLX_CLIPLoader), loaded lazily and kept until released.
public final class StandaloneTextEncoder: FlowTextEncoding, Qwen21ReferenceEncoding {
    public let family: String
    /// stable identity (loader key) for caching generated text across runs
    public var cacheKey = ""
    /// Observed memory retained after generation, cleared with the weights.
    public var generatorBytes = 0
    /// The file the weights come from (for estimating their memory)
    public var weightsURL: URL?
    private let make: () throws -> (String) throws -> MLXArray
    private var encodeFn: ((String) throws -> MLXArray)?
    /// Text generation (prompt enhancer) when the model has a language-model head.
    /// Image-grounded encoding: full chat text with vision blocks + RGB images [H, W, 3] in [0, 1] (Krea 2 / Qwen3-VL).
    public var grounded: ((_ text: String, _ images: [MLXArray]) throws -> MLXArray)?
    /// MOSS edit prompts: prompt with image markers + RGB images [H, W, 3] in [0, 1]
    public var mossGrounded: ((_ prompt: String, _ images: [MLXArray]) throws -> MossGroundedText)?
    public var generator: ((_ prompt: String, _ system: String, _ thinking: Bool, _ maxTokens: Int, _ sampling: TextSampling,
                            _ template: Bool, _ images: [MLXArray], _ progress: (Int, Int) -> Bool) throws -> String)?
    /// Ideogram 4.6 magic prompt (Qwen3-VL-8B + its LoRA): prompt, aspect ratio, reference images (shrunk) and their
    /// original sizes, LoRA files -> JSON caption.
    public var magicPrompt: ((_ prompt: String, _ aspectRatio: String, _ images: [MLXArray], _ sizes: [(Int, Int)], _ loras: [LoRASpec],
                              _ maxTokens: Int, _ sampling: TextSampling, _ progress: (Int, Int) -> Bool) throws -> String)?

    public var isPromptGenerator: Bool { family == "llm" || family == "qwen21-pe" || family == "gemma3" }

    public init(family: String, onRelease: (() -> Void)? = nil, make: @escaping () throws -> (String) throws -> MLXArray) {
        self.releaseHook = onRelease
        self.family = family
        self.make = make
    }

    public static func qwen21(weights: URL, tokenizerDir: URL) -> StandaloneTextEncoder {
        final class Box { var te: Qwen21TextEncoder? }
        let box = Box()
        func get() throws -> Qwen21TextEncoder {
            if let t = box.te { return t }
            let t = try Qwen21TextEncoder(weights: weights, tokenizerDir: tokenizerDir)
            box.te = t
            return t
        }
        let s = StandaloneTextEncoder(family: "qwen21") {
            let te = try get()
            return { te.encode($0) }
        }
        s.references = { try Qwen21TextEncoder.encodeReferences($0, images: $1, latents: $2, weights: weights, encoder: get) }
        s.releaseHook = { box.te = nil }
        return s
    }

    public static func flux2(weights: URL, tokenizerDir: URL) -> StandaloneTextEncoder {
        qwen3(family: "flux2", weights: weights, tokenizerDir: tokenizerDir, template: nil) { $0.flux2Context($1) }
    }

    public static func flux3(weights: URL, tokenizerDir: URL) -> StandaloneTextEncoder {
        qwen3(family: "flux3", weights: weights, tokenizerDir: tokenizerDir, template: nil) { $0.flux3Context($1) }
    }

    public static func krea2(weights: URL, tokenizerDir: URL) -> StandaloneTextEncoder {
        qwen3(family: "krea2", weights: weights, tokenizerDir: tokenizerDir, template: krea2Template) { $0.krea2Context($1) }
    }

    public static func ideogram4(weights: URL, tokenizerDir: URL) -> StandaloneTextEncoder {
        qwen3(family: "ideogram4", weights: weights, tokenizerDir: tokenizerDir, template: nil) { $0.ideogram4Context($1) }
    }

    /// Streams its 27 GB from disk for every prompt; nothing stays in memory.
    public static func minimaxH3(weights: URL, tokenizerDir: URL) -> StandaloneTextEncoder {
        StandaloneTextEncoder(family: "minimax_h3") {
            let te = try MiniMaxH3TextEncoder(weights: weights, tokenizerDir: tokenizerDir)
            return { try te.encode($0) }
        }
    }

    public static func zimage(weights: URL, tokenizerDir: URL) -> StandaloneTextEncoder {
        qwen3(family: "zimage", weights: weights, tokenizerDir: tokenizerDir, template: nil) { $0.encode($1) }
    }

    /// Qwen3 / Qwen3-VL text encoder kept in a box, with text generation (prompt enhancer).
    static func qwen3(family: String, weights: URL, tokenizerDir: URL, template: String?,
                      encode: @escaping (ZImageTextEncoder, String) -> MLXArray) -> StandaloneTextEncoder {
        final class Box { var te: ZImageTextEncoder? }
        let box = Box()
        func get() throws -> ZImageTextEncoder {
            if let t = box.te { return t }
            let t = try ZImageTextEncoder(weights: weights, tokenizerDir: tokenizerDir)
            box.te = t
            return t
        }
        let s = StandaloneTextEncoder(family: family) {
            let te = try get()
            return { encode(te, $0) }
        }
        s.generator = { prompt, system, thinking, maxTokens, sampling, useTemplate, images, progress in
            if !images.isEmpty { throw SDXLError.unsupported("This text encoder does not support image inputs.") }
            return try get().generate(prompt: prompt, systemPrompt: system, thinking: thinking, maxTokens: maxTokens, sampling: sampling,
                                      useTemplate: useTemplate, template: template, progress: progress)
        }
        if family == "krea2" {
            final class VisionBox { var v: Qwen3VLVision? }
            let vb = VisionBox()
            s.grounded = { text, images in
                if vb.v == nil { vb.v = try Qwen3VLVision(url: weights) }
                let c = try get().krea2GroundedContext(text, images: images, vision: vb.v!)
                eval(c)
                return c
            }
            s.releaseHook = { box.te = nil; vb.v = nil }
        } else if family == "ideogram4" {
            // magic prompt: the encoder with the LoRA on its linear layers (shares the weights) and a vision tower with
            // the LoRA merged, kept for the same LoRA files
            final class MagicBox { var key = ""; var te: ZImageTextEncoder?; var vision: Qwen3VLVision?; var visionLoRA: [String: [LoRAPair]] = [:] }
            let mb = MagicBox()
            s.magicPrompt = { prompt, ratio, images, sizes, loras, maxTokens, sampling, progress in
                let key = loras.map { "\($0.path)|\($0.strength)" }.joined(separator: ";")
                if mb.key != key || mb.te == nil {
                    let pairs = try Ideogram4MagicPrompt.readLoRA(loras)
                    mb.te = try get().quantizedForGeneration(pairs.text)
                    mb.visionLoRA = pairs.vision
                    mb.vision = nil
                    mb.key = key
                }
                if !images.isEmpty, mb.vision == nil { mb.vision = try Qwen3VLVision(url: weights, lora: mb.visionLoRA) }
                return try mb.te!.ideogram46MagicPrompt(prompt, aspectRatio: ratio, images: images, sizes: sizes, vision: mb.vision,
                                                        maxTokens: maxTokens, sampling: sampling, progress: progress)
            }
            s.releaseHook = { box.te = nil; mb.te = nil; mb.vision = nil; mb.key = "" }
        } else {
            s.releaseHook = { box.te = nil }
        }
        return s
    }

    public static func moss(weights: URL, tokenizer: URL) -> StandaloneTextEncoder {
        final class Box { var te: MossTextEncoder? }
        let box = Box()
        func get() throws -> MossTextEncoder {
            if let t = box.te { return t }
            let t = try MossTextEncoder(weights: weights, tokenizerJSON: tokenizer)
            box.te = t
            return t
        }
        let s = StandaloneTextEncoder(family: "moss-image") {
            let te = try get()
            return { te.encode($0) }
        }
        s.mossGrounded = { try get().encodeGrounded($0, images: $1) }
        s.generator = { prompt, system, thinking, maxTokens, sampling, template, images, progress in
            try get().generate(prompt: prompt, systemPrompt: system, thinking: thinking, maxTokens: maxTokens, sampling: sampling,
                               useTemplate: template, images: images, progress: progress)
        }
        s.releaseHook = { box.te = nil }
        return s
    }

    /// Qwen3.5 / Qwen3.8 prompt enhancer (SDMLX qwen21_pe types): generation only, no conditioning.
    public static func qwen35(directory: URL) -> StandaloneTextEncoder {
        final class Box { var lm: Qwen35LM? }
        let box = Box()
        func get() throws -> Qwen35LM {
            if let m = box.lm { return m }
            let m = try Qwen35LM.load(directory: directory)
            box.lm = m
            return m
        }
        let s = StandaloneTextEncoder(family: "qwen21-pe") {
            throw SDXLError.unsupported("The prompt enhancer generates text only. Connect SDMLX Generate Prompt.")
        }
        s.generator = { prompt, system, thinking, maxTokens, sampling, template, images, progress in
            try get().generate(prompt: prompt, systemPrompt: system, thinking: thinking, maxTokens: maxTokens, sampling: sampling,
                               useTemplate: template, images: images, progress: progress)
        }
        s.releaseHook = { box.lm = nil }
        return s
    }

    /// LTX-2.3 Gemma 3 as prompt generator (SDMLX gemma3_prompt)
    public static func gemma3(directory: URL) -> StandaloneTextEncoder {
        final class Box { var g: Gemma3Generator? }
        let box = Box()
        let s = StandaloneTextEncoder(family: "gemma3") {
            throw SDXLError.unsupported("Gemma 3 generates text only here.")
        }
        s.generator = { prompt, system, _, maxTokens, sampling, template, images, progress in
            if box.g == nil { box.g = try Gemma3Generator(dir: directory) }
            return try box.g!.generate(prompt: prompt, systemPrompt: system, maxTokens: maxTokens, sampling: sampling,
                                       useTemplate: template, images: images, progress: progress)
        }
        s.releaseHook = { box.g = nil }
        return s
    }

    var releaseHook: (() -> Void)?
    /// Qwen Image 2.1 reference prompts
    var references: ((_ prompts: [String], _ images: [MLXArray], _ latents: Bool) throws -> [(context: MLXArray, slots: [Int])])?

    public func encodeReferences(_ prompts: [String], images: [MLXArray], latents: Bool) throws -> [(context: MLXArray, slots: [Int])] {
        guard let references else { throw SDXLError.unsupported("Reference images in prompts require the Qwen Image 2.1 text encoder.") }
        return try references(prompts, images, latents)
    }

    public func encodeText(_ text: String) throws -> MLXArray {
        if encodeFn == nil { encodeFn = try make() }
        let c = try encodeFn!(text)
        eval(c)
        return c
    }

    public func releaseTextEncoder() {
        generatorBytes = 0
        encodeFn = nil
        releaseHook?()
        Memory.clearCache()
    }
}
