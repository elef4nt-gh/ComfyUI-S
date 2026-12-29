// 🍏 SDMLX Mask Crop: Mask Bounding Box (ComfyUI Essentials) plus the choice to cover everything outside the painted
// shape with a colour.

import Foundation
import MLX
import SDXLEngine

/// "#rrggbb" (or "rrggbb", "#rgb", "#rrggbbaa") -> RGB 0...1; nil when it cannot be read.
func parseHexColor(_ s: String) -> [Float]? {
    var h = s.trimmingCharacters(in: .whitespaces).lowercased()
    if h.hasPrefix("#") { h.removeFirst() }
    if h.count == 3 { h = h.map { "\($0)\($0)" }.joined() }
    if h.count == 8 { h = String(h.prefix(6)) }  // #rrggbbaa from the colour picker: opacity is ignored
    guard h.count == 6, let v = UInt32(h, radix: 16) else { return nil }
    return [Float((v >> 16) & 255) / 255, Float((v >> 8) & 255) / 255, Float(v & 255) / 255]
}

func maskCropNode() -> NodeDef {
    let modes = ["bounding box", "mask only"]
    return NodeDef(
        name: "SDMLX_MaskCrop", displayName: "🍏 SDMLX Mask Crop", category: "SDMLX/Mask", pythonModule: "custom_nodes.sdmlx",
        description: "Crop to the mask. An empty or disconnected mask passes the full image through unchanged. Choose bounding box to keep the surrounding rectangle or mask only to fill the area outside the painted shape with the selected color.",
        required: [
            ("image", ["IMAGE"]),
            ("mode", [modes, ["default": "bounding box",
                              "tooltip": "Bounding box keeps the rectangle around the mask. Mask only fills the area outside the shape with fill_color."]]),
            ("fill_color", ["COLOR", ["default": "#000000", "tooltip": "Fill color outside the mask in mask only mode."]]),
            ("padding", ["INT", ["default": 0, "min": 0, "max": 4096, "step": 1, "tooltip": "Padding around the mask in pixels."]]),
            ("blur", ["INT", ["default": 0, "min": 0, "max": 256, "step": 1, "tooltip": "Soften the mask edge before cropping."]]),
        ],
        optional: [("mask", ["MASK"])],
        outputs: ["IMAGE", "MASK", "INT", "INT", "INT", "INT"], outputNames: ["image", "mask", "x", "y", "width", "height"],
        run: { inputs, _ in
            let original = try imageInput(inputs, "image")
            let H = original.height, W = original.width
            func fullFrame() -> NodeResult {
                let empty = MLXArray.zeros([original.count, H, W], dtype: .float32)
                return NodeResult(outputs: [.images(original), .mask(empty), .int(0), .int(0), .int(W), .int(H)])
            }
            guard let mask = maskInput(inputs, "mask") else { return fullFrame() }
            var m = clip(mask, min: 0, max: 1)
            let blur = asInt(inputs["blur"]) ?? 0, pad = asInt(inputs["padding"]) ?? 0
            let resize = m.dim(1) != H || m.dim(2) != W
            // Skip resizing LoadImage's empty 64×64 placeholder or blurring an empty mask.
            if (resize || blur > 0) && m.max().item(Float.self) == 0 { return fullFrame() }
            if resize { m = MaskOps.fit(m, width: W, height: H) }
            if blur > 0 { m = gaussianBlur(m, kernel: blur) }
            let any = m.max(axis: 0)
            let rows = (any.max(axis: 1) .> 0).asArray(Bool.self), cols = (any.max(axis: 0) .> 0).asArray(Bool.self)
            guard let top = rows.firstIndex(of: true), let bottom = rows.lastIndex(of: true),
                  let left = cols.firstIndex(of: true), let right = cols.lastIndex(of: true)
            else { return fullFrame() }
            let x1 = max(0, left - pad), x2 = min(W, right + 1 + pad), y1 = max(0, top - pad), y2 = min(H, bottom + 1 + pad)

            // one image per mask (the last image is repeated), or one mask for all images
            let n = max(original.count, m.dim(0))
            let img = SDXLImages(pixels: original.pixels.take(MLXArray((0 ..< n).map { Int32(min($0, original.count - 1)) }), axis: 0))
            let masks = m.take(MLXArray((0 ..< n).map { Int32(min($0, m.dim(0) - 1)) }), axis: 0)
            let cropMask = masks[0..., y1 ..< y2, x1 ..< x2]
            var pixels = imageFloat(img)[0..., y1 ..< y2, x1 ..< x2, 0...]
            if (inputs["mode"] as? String) == "mask only" {
                let text = inputs["fill_color"] as? String ?? "#000000"
                guard let rgb = parseHexColor(text) else { throw NodeError("Mask Crop: enter a hex color such as #000000 for fill_color. Received \(text).") }
                let a = cropMask.expandedDimensions(axis: -1)
                pixels = pixels * a + MLXArray(rgb).reshaped(1, 1, 1, 3) * (1 - a)
            }
            return NodeResult(outputs: [.images(imagesFrom(pixels)), .mask(cropMask), .int(x1), .int(y1), .int(x2 - x1), .int(y2 - y1)])
        })
}
