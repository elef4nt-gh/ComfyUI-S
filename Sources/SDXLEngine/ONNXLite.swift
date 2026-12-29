// A small ONNX reader and interpreter on MLX, enough for the InsightFace buffalo_l models used by the SDMLX ArcFace
// conditioning (SCRFD det_10g and ArcFace w600k_r50): Conv, Relu, PRelu, BatchNormalization, MaxPool, AveragePool, Add,
// Mul, Sigmoid, Resize (nearest), Transpose, Reshape, Flatten, Gemm and the integer shape ops around Resize.
// The weights stay in the user's .onnx files; nothing is converted on disk.

import Foundation
import MLX

// MARK: - Protobuf

struct ProtoReader {
    let data: Data
    var pos: Int
    let end: Int
    init(_ data: Data, _ range: Range<Int>? = nil) {
        self.data = data
        pos = range?.lowerBound ?? data.startIndex
        end = range?.upperBound ?? data.endIndex
    }
    var atEnd: Bool { pos >= end }

    mutating func varint() throws -> UInt64 {
        var r: UInt64 = 0, shift: UInt64 = 0
        while true {
            guard pos < end else { throw SDXLError.unsupported("ONNX: unexpected end of file.") }
            let b = data[pos]; pos += 1
            r |= UInt64(b & 0x7F) << shift
            if b & 0x80 == 0 { return r }
            shift += 7
            if shift > 63 { throw SDXLError.unsupported("ONNX: invalid number.") }
        }
    }

    /// (field, wire type, payload): varint/fixed as value, length-delimited as byte range
    enum Payload { case int(UInt64), bytes(Range<Int>) }
    mutating func next() throws -> (Int, Payload) {
        let key = try varint()
        let field = Int(key >> 3), wire = Int(key & 7)
        switch wire {
        case 0: return (field, .int(try varint()))
        case 1:
            guard pos + 8 <= end else { throw SDXLError.unsupported("ONNX: unexpected end of file.") }
            var v: UInt64 = 0
            for i in 0 ..< 8 { v |= UInt64(data[pos + i]) << (8 * UInt64(i)) }
            pos += 8; return (field, .int(v))
        case 2:
            let n = Int(try varint())
            guard pos + n <= end else { throw SDXLError.unsupported("ONNX: unexpected end of file.") }
            defer { pos += n }
            return (field, .bytes(pos ..< pos + n))
        case 5:
            guard pos + 4 <= end else { throw SDXLError.unsupported("ONNX: unexpected end of file.") }
            var v: UInt64 = 0
            for i in 0 ..< 4 { v |= UInt64(data[pos + i]) << (8 * UInt64(i)) }
            pos += 4; return (field, .int(v))
        default: throw SDXLError.unsupported("ONNX: unknown Protobuf format.")
        }
    }

    func string(_ r: Range<Int>) -> String { String(decoding: data[r], as: UTF8.self) }

    /// packed or single varints
    func varints(_ p: Payload) throws -> [Int64] {
        switch p {
        case .int(let v): return [Int64(bitPattern: v)]
        case .bytes(let r):
            var sub = ProtoReader(data, r), out: [Int64] = []
            while !sub.atEnd { out.append(Int64(bitPattern: try sub.varint())) }
            return out
        }
    }

    func floats(_ p: Payload) -> [Float] {
        switch p {
        case .int(let v): return [Float(bitPattern: UInt32(truncatingIfNeeded: v))]
        case .bytes(let r):
            let n = (r.upperBound - r.lowerBound) / 4
            var out = [Float](repeating: 0, count: n)
            out.withUnsafeMutableBytes { dst in
                data.copyBytes(to: dst.bindMemory(to: UInt8.self), from: r.lowerBound ..< r.lowerBound + 4 * n)
            }
            return out
        }
    }
}

// MARK: - Model

public final class ONNXLite {
    struct Attr { var i: Int64?; var f: Float?; var s: String?; var ints: [Int64] = []; var floats: [Float] = [] }
    struct Node { var op = "", inputs: [String] = [], outputs: [String] = [], attrs: [String: Attr] = [:] }
    enum Tensor { case float(MLXArray), ints([Int64]) }

    var nodes: [Node] = []
    var initializers: [String: Tensor] = [:]
    var inputNames: [String] = []
    public private(set) var outputNames: [String] = []

    public init(url: URL) throws {
        let data = try Data(contentsOf: url, options: .alwaysMapped)
        var r = ProtoReader(data)
        var graph: Range<Int>?
        while !r.atEnd { let (f, p) = try r.next(); if f == 7, case .bytes(let g) = p { graph = g } }
        guard let graph else { throw SDXLError.unsupported("Missing ONNX graph: \(url.lastPathComponent)") }
        var g = ProtoReader(data, graph)
        while !g.atEnd {
            let (f, p) = try g.next()
            guard case .bytes(let b) = p else { continue }
            switch f {
            case 1: nodes.append(try Self.node(data, b))
            case 5: let (name, t) = try Self.tensor(data, b); initializers[name] = t
            case 11, 12:
                var v = ProtoReader(data, b)
                while !v.atEnd {
                    let (vf, vp) = try v.next()
                    if vf == 1, case .bytes(let nb) = vp { if f == 11 { inputNames.append(v.string(nb)) } else { outputNames.append(v.string(nb)) } }
                }
            default: break
            }
        }
        inputNames.removeAll { initializers[$0] != nil }
        // weights to MLX layouts once: conv kernels [O, I, kh, kw] -> [O, kh, kw, I]
        var transposed: Set<String> = []
        for n in nodes where n.op == "Conv" {
            if n.inputs.count > 1, transposed.insert(n.inputs[1]).inserted,
               case .float(let w)? = initializers[n.inputs[1]], w.ndim == 4 {
                initializers[n.inputs[1]] = .float(w.transposed(0, 2, 3, 1))
            }
        }
        eval(initializers.values.compactMap { if case .float(let a) = $0 { return a }; return nil })
    }

    static func node(_ data: Data, _ range: Range<Int>) throws -> Node {
        var r = ProtoReader(data, range), n = Node()
        while !r.atEnd {
            let (f, p) = try r.next()
            switch (f, p) {
            case (1, .bytes(let b)): n.inputs.append(r.string(b))
            case (2, .bytes(let b)): n.outputs.append(r.string(b))
            case (4, .bytes(let b)): n.op = r.string(b)
            case (5, .bytes(let b)):
                var a = ProtoReader(data, b), name = "", attr = Attr()
                while !a.atEnd {
                    let (af, ap) = try a.next()
                    switch (af, ap) {
                    case (1, .bytes(let s)): name = a.string(s)
                    case (2, _): attr.f = a.floats(ap).first
                    case (3, _): attr.i = try a.varints(ap).first
                    case (4, .bytes(let s)): attr.s = a.string(s)
                    case (7, _): attr.floats += a.floats(ap)
                    case (8, _): attr.ints += try a.varints(ap)
                    default: break
                    }
                }
                n.attrs[name] = attr
            default: break
            }
        }
        return n
    }

    static func tensor(_ data: Data, _ range: Range<Int>) throws -> (String, Tensor) {
        var r = ProtoReader(data, range)
        var dims: [Int64] = [], type = 0, name = "", raw: Range<Int>?, floatData: [Float] = [], intData: [Int64] = []
        while !r.atEnd {
            let (f, p) = try r.next()
            switch (f, p) {
            case (1, _): dims += try r.varints(p)
            case (2, .int(let v)): type = Int(v)
            case (4, _): floatData += r.floats(p)
            case (7, _): intData += try r.varints(p)
            case (8, .bytes(let b)): name = r.string(b)
            case (9, .bytes(let b)): raw = b
            default: break
            }
        }
        let shape = dims.map { Int($0) }
        switch type {
        case 1:  // float
            if let raw { floatData = r.floats(.bytes(raw)) }
            return (name, .float(MLXArray(floatData, shape)))
        case 7:  // int64
            if let raw {
                intData = stride(from: raw.lowerBound, to: raw.upperBound - 7, by: 8).map { i in
                    var v: UInt64 = 0
                    for k in 0 ..< 8 { v |= UInt64(data[i + k]) << (8 * UInt64(k)) }
                    return Int64(bitPattern: v)
                }
            }
            return (name, .ints(intData))
        default: throw SDXLError.unsupported("ONNX: unsupported data type \(type) (\(name)).")
        }
    }

    // MARK: run

    /// Values: 4D image tensors are kept NHWC (`nhwc`), everything else in ONNX layout.
    struct Value { var a: MLXArray; var nhwc: Bool }

    /// `input`: NCHW logical image as NHWC [N, H, W, C] float. Returns the graph outputs in ONNX layout.
    public func run(_ input: MLXArray) throws -> [String: MLXArray] {
        var vals: [String: Value] = [:], ints: [String: [Int64]] = [:]
        vals[inputNames[0]] = Value(a: input, nhwc: true)
        for (k, t) in initializers {
            switch t { case .float(let a): vals[k] = Value(a: a, nhwc: false); case .ints(let i): ints[k] = i }
        }
        func onnx(_ v: Value) -> MLXArray { v.nhwc ? v.a.transposed(0, 3, 1, 2) : v.a }
        func get(_ n: String) throws -> Value {
            guard let v = vals[n] else { throw SDXLError.unsupported("ONNX: missing value \(n).") }
            return v
        }
        for n in nodes {
            let out = n.outputs[0]
            switch n.op {
            case "Conv":
                let x = try get(n.inputs[0])
                guard x.nhwc, case .float(let w)? = initializers[n.inputs[1]] else { throw SDXLError.unsupported("ONNX Conv: input") }
                let pads = n.attrs["pads"]?.ints ?? [0, 0, 0, 0], st = n.attrs["strides"]?.ints ?? [1, 1]
                let dil = n.attrs["dilations"]?.ints ?? [1, 1], groups = Int(n.attrs["group"]?.i ?? 1)
                var xa = x.a
                if pads[0] != pads[2] || pads[1] != pads[3] {
                    xa = MLX.padded(xa, widths: [0, .init((Int(pads[0]), Int(pads[2]))), .init((Int(pads[1]), Int(pads[3]))), 0])
                }
                let sym = pads[0] == pads[2] && pads[1] == pads[3]
                var y = conv2d(xa, w, stride: .init((Int(st[0]), Int(st[1]))),
                               padding: sym ? .init((Int(pads[0]), Int(pads[1]))) : .init(0),
                               dilation: .init((Int(dil[0]), Int(dil[1]))), groups: groups)
                if n.inputs.count > 2, let b = vals[n.inputs[2]] { y = y + b.a }
                vals[out] = Value(a: y, nhwc: true)
            case "Relu":
                let x = try get(n.inputs[0]); vals[out] = Value(a: maximum(x.a, 0), nhwc: x.nhwc)
            case "Sigmoid":
                let x = try get(n.inputs[0]); vals[out] = Value(a: sigmoid(x.a), nhwc: x.nhwc)
            case "PRelu":
                let x = try get(n.inputs[0]), s = try get(n.inputs[1]).a
                let slope = x.nhwc ? s.reshaped(-1) : s
                vals[out] = Value(a: maximum(x.a, 0) + slope * minimum(x.a, 0), nhwc: x.nhwc)
            case "BatchNormalization":
                let x = try get(n.inputs[0])
                let sc = try get(n.inputs[1]).a, b = try get(n.inputs[2]).a, m = try get(n.inputs[3]).a, v = try get(n.inputs[4]).a
                let eps = n.attrs["epsilon"]?.f ?? 1e-5
                let k = sc / sqrt(v + eps)
                let shape: [Int] = x.nhwc ? [-1] : [1, -1] + [Int](repeating: 1, count: max(0, x.a.ndim - 2))
                vals[out] = Value(a: (x.a - m.reshaped(shape)) * k.reshaped(shape) + b.reshaped(shape), nhwc: x.nhwc)
            case "Add", "Mul":
                var x = try get(n.inputs[0]), y = try get(n.inputs[1])
                if x.nhwc != y.nhwc && x.a.ndim == 4 && y.a.ndim == 4 { x = Value(a: onnx(x), nhwc: false); y = Value(a: onnx(y), nhwc: false) }
                let nh = x.a.ndim == 4 ? x.nhwc : y.nhwc
                vals[out] = Value(a: n.op == "Add" ? x.a + y.a : x.a * y.a, nhwc: nh)
            case "MaxPool", "AveragePool":
                let x = try get(n.inputs[0])
                guard x.nhwc else { throw SDXLError.unsupported("ONNX Pool: input") }
                let k = n.attrs["kernel_shape"]!.ints.map { Int($0) }, st = (n.attrs["strides"]?.ints ?? [1, 1]).map { Int($0) }
                let ceil = (n.attrs["ceil_mode"]?.i ?? 0) == 1
                vals[out] = Value(a: Self.pool(x.a, kernel: k, stride: st, ceil: ceil, max: n.op == "MaxPool"), nhwc: true)
            case "Resize":
                let x = try get(n.inputs[0])
                guard x.nhwc, n.attrs["mode"]?.s ?? "nearest" == "nearest" else { throw SDXLError.unsupported("ONNX Resize: only nearest is supported") }
                let h = x.a.dim(1), w = x.a.dim(2)
                var oh = h, ow = w
                if n.inputs.count > 3, let s = ints[n.inputs[3]], s.count == 4 { oh = Int(s[2]); ow = Int(s[3]) }
                else if n.inputs.count > 2, let sc = vals[n.inputs[2]]?.a, sc.size == 4 {
                    let f = sc.asArray(Float.self); oh = Int(Float(h) * f[2]); ow = Int(Float(w) * f[3])
                }
                let yi = MLXArray((0 ..< oh).map { Int32(min(h - 1, $0 * h / oh)) }), xi = MLXArray((0 ..< ow).map { Int32(min(w - 1, $0 * w / ow)) })
                vals[out] = Value(a: x.a.take(yi, axis: 1).take(xi, axis: 2), nhwc: true)
            case "Shape":
                if let x = vals[n.inputs[0]] { ints[out] = onnxShape(x).map { Int64($0) } }
            case "Gather":
                guard let d = ints[n.inputs[0]], let idx = ints[n.inputs[1]] else { throw SDXLError.unsupported("ONNX Gather: shapes only") }
                ints[out] = idx.map { d[Int($0 < 0 ? $0 + Int64(d.count) : $0)] }
            case "Unsqueeze":
                ints[out] = ints[n.inputs[0]]
            case "Concat":
                if n.inputs.allSatisfy({ ints[$0] != nil }) { ints[out] = n.inputs.flatMap { ints[$0]! } }
                else {
                    let xs = try n.inputs.map { onnx(try get($0)) }
                    vals[out] = Value(a: concatenated(xs, axis: Int(n.attrs["axis"]?.i ?? 0)), nhwc: false)
                }
            case "Slice":
                guard let d = ints[n.inputs[0]], let s = ints[n.inputs[1]]?.first, let e = ints[n.inputs[2]]?.first else { throw SDXLError.unsupported("ONNX Slice: shapes only") }
                let c = Int64(d.count)
                let lo = Int(max(0, min(c, s < 0 ? s + c : s))), hi = Int(max(0, min(c, e < 0 ? e + c : e)))
                ints[out] = lo < hi ? Array(d[lo ..< hi]) : []
            case "Transpose":
                let x = onnx(try get(n.inputs[0]))
                vals[out] = Value(a: x.transposed(axes: n.attrs["perm"]!.ints.map { Int($0) }), nhwc: false)
            case "Reshape":
                let x = onnx(try get(n.inputs[0]))
                guard let s = ints[n.inputs[1]] else { throw SDXLError.unsupported("ONNX Reshape: missing shape") }
                let shape = s.enumerated().map { i, v in v == 0 ? x.dim(i) : Int(v) }
                vals[out] = Value(a: x.reshaped(shape), nhwc: false)
            case "Flatten":
                let x = onnx(try get(n.inputs[0]))
                let axis = Int(n.attrs["axis"]?.i ?? 1)
                let lead = x.shape[..<axis].reduce(1, *)
                vals[out] = Value(a: x.reshaped(lead, -1), nhwc: false)
            case "Gemm":
                let x = onnx(try get(n.inputs[0])), w = try get(n.inputs[1]).a
                let tb = (n.attrs["transB"]?.i ?? 0) == 1, ta = (n.attrs["transA"]?.i ?? 0) == 1
                var y = matmul(ta ? x.T : x, tb ? w.T : w) * (n.attrs["alpha"]?.f ?? 1)
                if n.inputs.count > 2, let c = vals[n.inputs[2]] { y = y + c.a * (n.attrs["beta"]?.f ?? 1) }
                vals[out] = Value(a: y, nhwc: false)
            case "Dropout", "Identity":
                vals[out] = try get(n.inputs[0])
            default:
                throw SDXLError.unsupported("Unsupported ONNX operation \(n.op).")
            }
        }
        var result: [String: MLXArray] = [:]
        for o in outputNames { if let v = vals[o] { result[o] = onnx(v) } }
        eval(Array(result.values))
        return result
    }

    func onnxShape(_ v: Value) -> [Int] { v.nhwc ? [v.a.dim(0), v.a.dim(3), v.a.dim(1), v.a.dim(2)] : v.a.shape }

    /// NHWC pooling; ceil mode windows past the edge average only their valid elements (count_include_pad = 0)
    static func pool(_ x: MLXArray, kernel k: [Int], stride s: [Int], ceil: Bool, max isMax: Bool) -> MLXArray {
        let h = x.dim(1), w = x.dim(2)
        func outSize(_ n: Int, _ k: Int, _ s: Int) -> Int { ceil ? (n - k + s - 1) / s + 1 : (n - k) / s + 1 }
        let oh = outSize(h, k[0], s[0]), ow = outSize(w, k[1], s[1])
        let ph = max(0, (oh - 1) * s[0] + k[0] - h), pw = max(0, (ow - 1) * s[1] + k[1] - w)
        var xp = x, ones = MLXArray.ones([1, h, w, 1], dtype: x.dtype)
        if ph > 0 || pw > 0 {
            xp = MLX.padded(x, widths: [0, .init((0, ph)), .init((0, pw)), 0], value: MLXArray(isMax ? -Float.infinity : 0))
            ones = MLX.padded(ones, widths: [0, .init((0, ph)), .init((0, pw)), 0])
        }
        var acc: MLXArray?, cnt: MLXArray?
        for dy in 0 ..< k[0] {
            for dx in 0 ..< k[1] {
                let sl = xp[0..., .stride(from: dy, to: dy + (oh - 1) * s[0] + 1, by: s[0]), .stride(from: dx, to: dx + (ow - 1) * s[1] + 1, by: s[1])]
                if isMax { acc = acc.map { maximum($0, sl) } ?? sl }
                else {
                    let c = ones[0..., .stride(from: dy, to: dy + (oh - 1) * s[0] + 1, by: s[0]), .stride(from: dx, to: dx + (ow - 1) * s[1] + 1, by: s[1])]
                    acc = acc.map { $0 + sl } ?? sl; cnt = cnt.map { $0 + c } ?? c
                }
            }
        }
        return isMax ? acc! : acc! / cnt!
    }
}
