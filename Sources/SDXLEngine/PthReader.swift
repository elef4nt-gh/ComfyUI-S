// Reads PyTorch checkpoints (.pth / .pt / .ckpt) without Python: the zip format (archive/data.pkl + archive/data/<key>)
// and the legacy format (magic, protocol, sys info, main pickle, storage key list, raw storages). Only the pickle
// opcodes a state_dict needs; tensors are rebuilt from their storages (contiguous, standard strides).

import Compression
import Foundation
import MLX

public enum PthReader {
    indirect enum PV {
        case none, bool(Bool), int(Int), float(Double), string(String), bytes([UInt8])
        case list([PV]), tuple([PV]), dict([(PV, PV)])
        case global(String)          // module.name
        case storage(key: String, dtype: String, numel: Int)
        case tensor(storageKey: String, dtype: String, offset: Int, shape: [Int], stride: [Int])
        case object(String, [PV])    // reduced unknown objects
        case mark

        var str: String? { if case .string(let s) = self { return s }; return nil }
        var int: Int? { if case .int(let i) = self { return i }; return nil }
        var items: [PV] {
            switch self { case .tuple(let a), .list(let a): return a; default: return [] }
        }
    }

    struct PickleError: Error, LocalizedError {
        let message: String
        var errorDescription: String? { "Cannot read PyTorch file: \(message)" }
    }

    /// Pickle machine; `persistentLoad` turns a persistent id into a value (storages)
    static func unpickle(_ data: Data, start: Int = 0, persistentLoad: (PV) throws -> PV) throws -> (PV, Int) {
        var i = start
        let base = data.startIndex
        var stack: [PV] = []
        var memo: [Int: PV] = [:]
        func slice(_ n: Int) throws -> Data {
            guard n >= 0, i <= data.count, n <= data.count - i else { throw PickleError(message: "Unexpected end of file") }
            defer { i += n }
            return data[(base + i) ..< (base + i + n)]
        }
        func u8() throws -> UInt8 {
            guard i < data.count else { throw PickleError(message: "Unexpected end of file") }
            defer { i += 1 }
            return data[base + i]
        }
        func le(_ n: Int) throws -> Int {
            let s = try slice(n)
            var v = 0
            for k in 0 ..< n { v |= Int(s[s.startIndex + k]) << (8 * k) }
            return v
        }
        func text(_ n: Int) throws -> String {
            String(decoding: try slice(n), as: UTF8.self)
        }
        func line() throws -> String {
            var s: [UInt8] = []
            while true { let c = try u8(); if c == 10 { break }; s.append(c) }
            return String(decoding: s, as: UTF8.self)
        }
        func pop() throws -> PV {
            guard let v = stack.popLast() else { throw PickleError(message: "Stack underflow") }
            return v
        }
        func peek() throws -> PV {
            guard let v = stack.last else { throw PickleError(message: "Stack underflow") }
            return v
        }
        func popMark() -> [PV] {
            var items: [PV] = []
            while let last = stack.popLast() {
                if case .mark = last { break }
                items.append(last)
            }
            return items.reversed()
        }
        func reduce(_ f: PV, _ args: [PV]) throws -> PV {
            guard case .global(let name) = f else { return .object("?", args) }
            switch name {
            case "collections.OrderedDict", "builtins.dict": return .dict([])
            case "torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_tensor":
                guard args.count >= 4, case .storage(let key, let dtype, _) = args[0] else { throw PickleError(message: "Tensor without storage") }
                let shape = args[2].items.compactMap(\.int), stride = args[3].items.compactMap(\.int)
                return .tensor(storageKey: key, dtype: dtype, offset: args[1].int ?? 0, shape: shape, stride: stride)
            case "torch._utils._rebuild_parameter":
                guard args.count >= 1 else { throw PickleError(message: "Parameter without tensor") }
                return args[0]
            default:
                return .object(name, args)
            }
        }
        while true {
            let op = try u8()
            switch op {
            case 0x80: _ = try u8()                                    // PROTO
            case 0x95: _ = try slice(8)                                // FRAME
            case 0x2E: return (stack.last ?? .none, i)                  // STOP
            case 0x28: stack.append(.mark)                              // MARK
            case 0x4E: stack.append(.none)                              // NONE
            case 0x88: stack.append(.bool(true))
            case 0x89: stack.append(.bool(false))
            case 0x4B: stack.append(.int(try le(1)))                    // BININT1
            case 0x4D: stack.append(.int(try le(2)))                    // BININT2
            case 0x4A: stack.append(.int(Int(Int32(truncatingIfNeeded: try le(4)))))  // BININT
            case 0x8A:                                                  // LONG1
                let n = Int(try u8())
                let s = try slice(n)
                var v = 0
                for k in 0 ..< min(n, 8) { v |= Int(s[s.startIndex + k]) << (8 * k) }
                if n > 0 && n < 8 && s[s.startIndex + n - 1] & 0x80 != 0 { v -= 1 << (8 * n) }
                stack.append(.int(v))
            case 0x47:                                                  // BINFLOAT (big endian)
                let s = try slice(8)
                var bits: UInt64 = 0
                for k in 0 ..< 8 { bits = bits << 8 | UInt64(s[s.startIndex + k]) }
                stack.append(.float(Double(bitPattern: bits)))
            case 0x58: let n = try le(4); stack.append(.string(try text(n)))      // BINUNICODE
            case 0x8C: let n = Int(try u8()); stack.append(.string(try text(n)))  // SHORT_BINUNICODE
            case 0x55: let n = Int(try u8()); stack.append(.string(try text(n)))  // SHORT_BINSTRING
            case 0x54: let n = try le(4); stack.append(.string(try text(n)))      // BINSTRING
            case 0x43: let n = Int(try u8()); stack.append(.bytes(Array(try slice(n))))  // SHORT_BINBYTES
            case 0x42: let n = try le(4); stack.append(.bytes(Array(try slice(n))))       // BINBYTES
            case 0x7D: stack.append(.dict([]))                          // EMPTY_DICT
            case 0x5D: stack.append(.list([]))                          // EMPTY_LIST
            case 0x29: stack.append(.tuple([]))                         // EMPTY_TUPLE
            case 0x74: stack.append(.tuple(popMark()))                  // TUPLE
            case 0x85: let a = try pop(); stack.append(.tuple([a]))
            case 0x86: let b = try pop(), a = try pop(); stack.append(.tuple([a, b]))
            case 0x87: let c = try pop(), b = try pop(), a = try pop(); stack.append(.tuple([a, b, c]))
            case 0x6C: stack.append(.list(popMark()))                   // LIST
            case 0x64:                                                  // DICT
                let items = popMark()
                stack.append(.dict(stride(from: 0, to: items.count - 1, by: 2).map { (items[$0], items[$0 + 1]) }))
            case 0x63:                                                  // GLOBAL
                let module = try line(), name = try line()
                stack.append(.global(module + "." + name))
            case 0x93:                                                  // STACK_GLOBAL
                let name = try pop(), module = try pop()
                stack.append(.global((module.str ?? "") + "." + (name.str ?? "")))
            case 0x71: memo[Int(try u8())] = try peek()                 // BINPUT
            case 0x72: memo[try le(4)] = try peek()                     // LONG_BINPUT
            case 0x94: memo[memo.count] = try peek()                    // MEMOIZE
            case 0x68: stack.append(memo[Int(try u8())] ?? .none)       // BINGET
            case 0x6A: stack.append(memo[try le(4)] ?? .none)           // LONG_BINGET
            case 0x51: let pid = try pop(); stack.append(try persistentLoad(pid))  // BINPERSID
            case 0x52:                                                  // REDUCE
                let args = try pop(), f = try pop()
                stack.append(try reduce(f, args.items))
            case 0x81:                                                  // NEWOBJ
                let args = try pop(), cls = try pop()
                stack.append(try reduce(cls, args.items))
            case 0x62: _ = try pop()                                    // BUILD (state ignored)
            case 0x73:                                                  // SETITEM
                let v = try pop(), k = try pop()
                if case .dict(var d) = try pop() { d.append((k, v)); stack.append(.dict(d)) }
            case 0x75:                                                  // SETITEMS
                let items = popMark()
                if case .dict(var d) = try pop() {
                    for j in stride(from: 0, to: items.count - 1, by: 2) { d.append((items[j], items[j + 1])) }
                    stack.append(.dict(d))
                }
            case 0x61:                                                  // APPEND
                let v = try pop()
                if case .list(var l) = try pop() { l.append(v); stack.append(.list(l)) }
            case 0x65:                                                  // APPENDS
                let items = popMark()
                if case .list(var l) = try pop() { l += items; stack.append(.list(l)) }
            default:
                throw PickleError(message: String(format: "Opcode 0x%02X at offset %d", op, i - 1))
            }
        }
    }

    static func dtypeOf(_ storageType: String) -> (DType, Int) {
        switch storageType {
        case let s where s.hasSuffix("HalfStorage"): return (.float16, 2)
        case let s where s.hasSuffix("BFloat16Storage"): return (.bfloat16, 2)
        case let s where s.hasSuffix("DoubleStorage"): return (.float32, 8)
        case let s where s.hasSuffix("LongStorage"): return (.int64, 8)
        case let s where s.hasSuffix("IntStorage"): return (.int32, 4)
        case let s where s.hasSuffix("ByteStorage"): return (.uint8, 1)
        default: return (.float32, 4)
        }
    }

    /// state_dict of a PyTorch checkpoint (unwrapping "params_ema" / "params" / "state_dict" / "model")
    public static func load(_ url: URL) throws -> [String: MLXArray] {
        let mapped = try Data(contentsOf: url, options: .alwaysMapped)
        var storages: [String: (offset: Int, count: Int, buffer: Data?)] = [:]
        var root: PV
        func persistent(_ pid: PV) throws -> PV {
            let t = pid.items
            guard t.count >= 5, t[0].str == "storage", case .global(let type) = t[1] else { return .none }
            let key = t[2].str ?? String(t[2].int ?? 0)
            return .storage(key: key, dtype: type, numel: t[4].int ?? 0)
        }
        if mapped.count > 4, mapped[mapped.startIndex] == 0x50, mapped[mapped.startIndex + 1] == 0x4B {
            // zip: read central directory
            let (entries, deflated) = try zipEntries(mapped)
            guard let pkl = entries.first(where: { $0.key.hasSuffix("/data.pkl") || $0.key == "data.pkl" }) else { throw PickleError(message: "Missing data.pkl") }
            let prefix = String(pkl.key.dropLast("data.pkl".count))
            func bytes(_ name: String, _ e: (offset: Int, count: Int)) throws -> Data {
                let raw = mapped[(mapped.startIndex + e.offset) ..< (mapped.startIndex + e.offset + e.count)]
                if let size = deflated[name] { return try inflate(raw, size: size) }
                return raw
            }
            root = try unpickle(try bytes(pkl.key, pkl.value), persistentLoad: persistent).0
            for (name, e) in entries where name.hasPrefix(prefix + "data/") {
                let key = String(name.dropFirst(prefix.count + 5))
                if deflated[name] != nil {
                    let b = try bytes(name, e)
                    storages[key] = (0, b.count, b)
                } else {
                    storages[key] = (e.offset, e.count, nil)
                }
            }
        } else {
            // legacy: magic number, protocol, sys info, root, storage keys, storages
            var pos = 0
            for _ in 0 ..< 3 { pos = try unpickle(mapped, start: pos, persistentLoad: persistent).1 }
            let (r, p1) = try unpickle(mapped, start: pos, persistentLoad: persistent)
            root = r
            let (keys, p2) = try unpickle(mapped, start: p1, persistentLoad: persistent)
            pos = p2
            var types: [String: Int] = [:]
            func collect(_ v: PV) {
                switch v {
                case .tensor(let k, let dt, _, _, _): types[k] = dtypeOf(dt).1
                case .dict(let d): d.forEach { collect($0.1) }
                case .list(let a), .tuple(let a): a.forEach(collect)
                default: break
                }
            }
            collect(root)
            for k in keys.items.compactMap({ $0.str }) {
                guard pos <= mapped.count - 8 else { throw PickleError(message: "Unexpected end of file") }
                let numelRaw = mapped.withUnsafeBytes { Int64(littleEndian: $0.loadUnaligned(fromByteOffset: pos, as: Int64.self)) }
                let size = types[k] ?? 4
                guard let numel = Int(exactly: numelRaw), numel >= 0, size > 0,
                      numel <= (mapped.count - pos - 8) / size else {
                    throw PickleError(message: "Invalid storage length for \(k)")
                }
                let count = numel * size
                storages[k] = (pos + 8, count, nil)
                pos += 8 + count
            }
        }
        // unwrap common containers
        func dict(_ v: PV) -> [(PV, PV)]? { if case .dict(let d) = v { return d }; return nil }
        guard var d = dict(root) else { throw PickleError(message: "Missing state_dict") }
        for wrapper in ["params_ema", "params", "state_dict", "model", "net_g"] {
            if let inner = d.first(where: { $0.0.str == wrapper }), let id = dict(inner.1), id.contains(where: { if case .tensor = $0.1 { return true }; return false }) || id.count > 0 {
                d = id
                break
            }
        }
        // nested dictionaries (IP-Adapter: image_proj / ip_adapter) become "outer.inner" names
        d = d.flatMap { k, v -> [(PV, PV)] in
            guard let outer = k.str, let inner = dict(v) else { return [(k, v)] }
            return inner.compactMap { e in e.0.str.map { (.string(outer + "." + $0), e.1) } }
        }
        var out: [String: MLXArray] = [:]
        for (k, v) in d {
            guard let name = k.str, case .tensor(let key, let type, let offset, let shape, let strides) = v, let st = storages[key] else { continue }
            let source = st.buffer ?? mapped
            let base = source.startIndex
            let (dt, size) = dtypeOf(type)
            guard offset >= 0, size > 0, shape.allSatisfy({ $0 >= 0 }) else { throw PickleError(message: "Invalid tensor metadata for \(name)") }
            var n = 1
            for dim in shape {
                let (next, overflow) = n.multipliedReportingOverflow(by: dim)
                guard !overflow else { throw PickleError(message: "Tensor size overflow for \(name)") }
                n = next
            }
            // contiguous strides? otherwise (e.g. channels_last) gather from the whole storage
            var contiguous = true, expect = 1
            for (d, s) in zip(shape, strides).reversed() where d > 1 { if s != expect { contiguous = false }; expect *= d }
            if !contiguous {
                let count = st.count / size
                let totalBytes = count * size
                guard st.offset >= 0, st.offset <= source.count, totalBytes <= source.count - st.offset else {
                    throw PickleError(message: "Tensor out of bounds: \(name)")
                }
                let flat = MLXArray(Data(source[(base + st.offset) ..< (base + st.offset + totalBytes)]), [count], dtype: dt)
                out[name] = asStrided(flat, shape, strides: strides, offset: offset).asType(dt) + MLXArray.zeros(shape, dtype: dt)
                continue
            }
            let (elemOffset, offOverflow) = offset.multipliedReportingOverflow(by: size)
            let (byteCount, countOverflow) = n.multipliedReportingOverflow(by: size)
            let (start, startOverflow) = st.offset.addingReportingOverflow(elemOffset)
            guard !offOverflow, !countOverflow, !startOverflow, start >= 0, start <= source.count,
                  byteCount <= source.count - start else {
                throw PickleError(message: "Tensor out of bounds: \(name)")
            }
            let bytes = Data(source[(base + start) ..< (base + start + byteCount)])
            var a: MLXArray
            if type.hasSuffix("DoubleStorage") {
                let doubles = bytes.withUnsafeBytes { Array($0.bindMemory(to: Double.self)) }
                a = MLXArray(doubles.map { Float($0) }, shape.isEmpty ? [1] : shape)
            } else {
                a = MLXArray(bytes, shape.isEmpty ? [1] : shape, dtype: dt)
            }
            if shape.isEmpty { a = a.reshaped([]) }
            out[name] = a
        }
        return out
    }

    /// raw DEFLATE -> bytes
    static func inflate(_ d: Data, size: Int) throws -> Data {
        guard size >= 0 else { throw PickleError(message: "Invalid decompressed size") }
        var out = Data(count: size)
        let n = d.withUnsafeBytes { src in
            out.withUnsafeMutableBytes { dst in
                guard let dstBase = dst.bindMemory(to: UInt8.self).baseAddress,
                      let srcBase = src.bindMemory(to: UInt8.self).baseAddress else { return 0 }
                return compression_decode_buffer(dstBase, size, srcBase, src.count, nil, COMPRESSION_ZLIB)
            }
        }
        guard n == size else { throw PickleError(message: "Decompression failed") }
        return out
    }

    /// zip central directory -> (name: (data offset, size), deflated name: uncompressed size); stored or deflated entries
    static func zipEntries(_ d: Data) throws -> (entries: [String: (offset: Int, count: Int)], deflated: [String: Int]) {
        let base = d.startIndex
        func u16(_ p: Int) throws -> Int {
            guard p >= 0, p <= d.count - 2 else { throw PickleError(message: "Corrupt ZIP directory") }
            return Int(d[base + p]) | Int(d[base + p + 1]) << 8
        }
        func u32(_ p: Int) throws -> Int {
            guard p >= 0, p <= d.count - 4 else { throw PickleError(message: "Corrupt ZIP directory") }
            return try u16(p) | u16(p + 2) << 16
        }
        func u64(_ p: Int) throws -> Int {
            guard p >= 0, p <= d.count - 8 else { throw PickleError(message: "Corrupt ZIP directory") }
            let raw = d.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(fromByteOffset: p, as: UInt64.self)) }
            guard let value = Int(exactly: raw) else { throw PickleError(message: "ZIP offset overflow") }
            return value
        }
        var eocd = d.count - 22
        while eocd >= 0 && !(d[base + eocd] == 0x50 && d[base + eocd + 1] == 0x4B && d[base + eocd + 2] == 5 && d[base + eocd + 3] == 6) { eocd -= 1 }
        guard eocd >= 0 else { throw PickleError(message: "Missing ZIP directory") }
        var count = try u16(eocd + 10), cd = try u32(eocd + 16)
        if cd == 0xFFFF_FFFF || count == 0xFFFF {  // zip64
            let loc = eocd - 20
            if loc >= 0, try u32(loc) == 0x0706_4B50 {
                let z = try u64(loc + 8)
                count = try u64(z + 32); cd = try u64(z + 48)
            }
        }
        var out: [String: (Int, Int)] = [:]
        var deflated: [String: Int] = [:]
        var p = cd
        for _ in 0 ..< count {
            guard try u32(p) == 0x0201_4B50 else { break }
            let method = try u16(p + 10)
            var csize = try u32(p + 20), usize = try u32(p + 24), local = try u32(p + 42)
            let nlen = try u16(p + 28), elen = try u16(p + 30), clen = try u16(p + 32)
            guard p + 46 <= d.count, nlen <= d.count - (p + 46) else { throw PickleError(message: "Corrupt ZIP directory") }
            let name = String(decoding: d[(base + p + 46) ..< (base + p + 46 + nlen)], as: UTF8.self)
            // zip64 extra field
            var e = p + 46 + nlen
            guard e <= d.count, elen <= d.count - e else { throw PickleError(message: "Corrupt ZIP directory") }
            let eEnd = e + elen
            while e + 4 <= eEnd {
                let id = try u16(e), sz = try u16(e + 2)
                guard sz <= eEnd - (e + 4) else { throw PickleError(message: "Corrupt ZIP directory") }
                if id == 1 {
                    var q = e + 4
                    if usize == 0xFFFF_FFFF { usize = try u64(q); q += 8 }
                    if csize == 0xFFFF_FFFF { csize = try u64(q); q += 8 }
                    if local == 0xFFFF_FFFF { local = try u64(q) }
                }
                e += 4 + sz
            }
            guard method == 0 || method == 8 else { throw PickleError(message: "ZIP method \(method) for \(name)") }
            let dataStart = local + 30 + (try u16(local + 26)) + (try u16(local + 28))
            guard dataStart >= 0, csize >= 0, dataStart <= d.count, csize <= d.count - dataStart else {
                throw PickleError(message: "ZIP entry out of bounds: \(name)")
            }
            out[name] = (dataStart, csize)
            if method == 8 {
                guard usize >= 0, usize <= (1 << 31) else { throw PickleError(message: "ZIP entry too large: \(name)") }
                deflated[name] = usize
            }
            p += 46 + nlen + elen + clen
        }
        return (out, deflated)
    }
}
