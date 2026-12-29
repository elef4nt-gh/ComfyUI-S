// Int8 matrix multiplication on the neural accelerators of M5 and later GPUs: int8 weights with one scale per output
// row, activations quantized to int8 per token on the fly, int32 accumulation, scaled back while writing.
// Kernel layout adapted from ccv (lib/nnc/mfa/kernels/NAInt8MatMulKernel.cpp, Copyright (c) 2010 Liu Liu, BSD 3-clause),
// whose register assembly in turn follows MLX Steel's gemm_nax.h (Apple Inc., MIT).
//
// Off by default until it is measured: COMFYSWIFT_INT8_GPU=1 switches it on.

import Foundation
import MLX

public enum Int8GPU {
    /// The kernels need Metal 4 tensor operations and a GPU with neural accelerators.
    public static let supported: Bool = {
        guard #available(macOS 26.2, *) else { return false }
        let chip = AneConfig.chipName()
        guard let r = chip.range(of: #"Apple M(\d+)"#, options: .regularExpression),
              let gen = Int(chip[r].dropFirst("Apple M".count)) else { return false }
        return gen >= 5
    }()
    static let setting = ProcessInfo.processInfo.environment["COMFYSWIFT_INT8_GPU"] ?? ""
    /// "1": INT8 files, "all": BF16 weights too (quantized while loading)
    public static let enabled = supported && (setting == "1" || setting == "all")
    static let convertsDense = supported && setting == "all"
    /// Below this many tokens the regular path is used (time and text embeddings).
    static let minimumTokens = 32

    static let quantizeKernel = MLXFast.metalKernel(
        name: "comfyswift_int8_quantize", inputNames: ["x"], outputNames: ["q", "s"], source: quantizeSource)
    static let matmulKernel = MLXFast.metalKernel(
        name: "comfyswift_int8_matmul", inputNames: ["a", "b", "sa", "sb"], outputNames: ["c"],
        source: matmulSource(adding: false), header: matmulHeader(adding: false))
    static let matmulAddKernel = MLXFast.metalKernel(
        name: "comfyswift_int8_matmul_add", inputNames: ["a", "b", "sa", "sb", "delta"], outputNames: ["c"],
        source: matmulSource(adding: true), header: matmulHeader(adding: true))

    /// Activations as int8 with one scale per token, optionally rotated first (ConvRot, blocks of 256).
    struct Activations {
        let q: MLXArray, scale: MLXArray, shape: [Int], type: DType
        init(_ x: MLXArray, hadamard: Bool) {
            let k = x.dim(-1)
            type = x.dtype == .float16 || x.dtype == .bfloat16 || x.dtype == .float32 ? x.dtype : .float32
            shape = x.shape
            let flat = x.reshaped(-1, k).asType(type)
            let o = quantizeKernel(
                [flat], template: [("T", type), ("K", k), ("ROTATE", hadamard)], grid: (256, flat.dim(0), 1), threadGroup: (256, 1, 1),
                outputShapes: [[flat.dim(0), k], [flat.dim(0)]], outputDTypes: [.int8, .float32])
            q = o[0]; scale = o[1]
        }
    }

    /// x · Wᵀ. `packed` holds the weight bytes as MLX 8-bit values (int8 + 128), `rowScale` one FP32 scale per row.
    static func matmul(_ x: Activations, packed: MLXArray, rowScale: MLXArray, n: Int, k: Int,
                       adding delta: MLXArray? = nil) -> MLXArray {
        let m = x.q.dim(0)
        var inputs = [x.q, packed, x.scale, rowScale]
        if let delta { inputs.append(delta.reshaped(m, n)) }
        let kernel = delta == nil ? matmulKernel : matmulAddKernel
        let y = kernel(
            inputs, template: [("T", x.type), ("N", n), ("K", k)],
            grid: (32 * ((n + 127) / 128), 4 * ((m + 63) / 64), 2), threadGroup: (32, 4, 2),
            outputShapes: [[m, n]], outputDTypes: [x.type])[0]
        return y.reshaped(Array(x.shape.dropLast()) + [n])
    }

    /// Add a runtime adapter at writeback, after rounding the base product to its original dtype.
    static func linear(_ x: MLXArray, _ weight: StoredWeight, adding delta: MLXArray) -> MLXArray? {
        guard let p = parts(weight), x.dim(-1) == p.k, x.size / p.k >= minimumTokens,
              delta.dtype == x.dtype, delta.shape == Array(x.shape.dropLast()) + [p.n],
              x.dtype == .bfloat16 || x.dtype == .float16 || x.dtype == .float32 else { return nil }
        return matmul(Activations(x, hadamard: p.hadamard), packed: p.packed, rowScale: p.rowScale,
                      n: p.n, k: p.k, adding: delta)
    }

    /// The parts of a weight this path can run, or nil.
    static func parts(_ w: StoredWeight) -> (packed: MLXArray, rowScale: MLXArray, n: Int, k: Int, hadamard: Bool)? {
        switch w {
        case .rowInt8(.quantized(let p, _, _, _, _, let s), let scale) where s.count == 2 && s[1] > 0:
            return (p, scale, s[0], s[1], false)
        case .rotated(.rowInt8(.quantized(let p, _, _, _, _, let s), let scale), let h)
            where s.count == 2 && h.dim(0) == 256 && s[1] >= 256 && s[1] % 256 == 0 && s[1] <= 65536:
            return (p, scale, s[0], s[1], true)
        default: return nil
        }
    }

    /// Products of one input with several weights; the activations are quantized once. nil when not applicable.
    static func linears(_ x: MLXArray, _ weights: [StoredWeight]) -> [MLXArray]? {
        let ps = weights.compactMap(parts)
        guard !ps.isEmpty, ps.count == weights.count, x.dim(-1) == ps[0].k,
              ps.allSatisfy({ $0.hadamard == ps[0].hadamard && $0.k == ps[0].k }),
              x.size / ps[0].k >= minimumTokens else { return nil }
        let a = Activations(x, hadamard: ps[0].hadamard)
        return ps.map { matmul(a, packed: $0.packed, rowScale: $0.rowScale, n: $0.n, k: $0.k) }
    }

    /// BF16 weight [N, K] as rotated int8 rows (the ConvRot form), nil when its size does not fit.
    static func quantize(_ w: MLXArray) -> StoredWeight? {
        guard w.ndim == 2, w.dim(1) % 256 == 0, w.dim(1) >= 1024, w.dim(0) >= 1024 else { return nil }
        let r = StoredWeight.rotate(w.asType(.float32), hadamardMatrix(256))
        let scale = maximum(abs(r).max(axis: 1, keepDims: true), MLXArray(Float(1e-12))) / 127
        let s = StoredWeight.comfyInt8(round(r / scale).asType(.int8), scale: scale, descriptor: "{\"convrot\":true}", int8GPU: true)
        s.evaluate()
        return s
    }

    /// Turns the large attention and feed-forward weights of a diffusion transformer into this form, one at a time.
    static func convert(_ weights: inout [String: StoredWeight]) throws {
        guard convertsDense else { return }
        let t0 = Date()
        var count = 0
        for k in weights.keys.sorted() where k.hasSuffix(".weight") && (k.contains("blocks.") || k.hasPrefix("layers.")) {
            try RunCancellation.check()
            let name = k.lowercased()
            guard !name.contains("adaln"), !name.contains("norm"), !name.contains("mod"), let w = weights[k], w.shape.count == 2, parts(w) == nil else { continue }
            switch w {
            case .dense, .quantized(_, _, _, _, 8, _), .rotated:
                guard let q = quantize(w.dense(.float32)) else { continue }
                weights[k] = q
                count += 1
            default: continue
            }
        }
        Memory.clearCache()
        print(String(format: "  8-bit GPU: converted %d weights (%.1f s)", count, Date().timeIntervalSince(t0)))
    }

    /// One threadgroup (8 SIMD groups) per token: largest absolute value, then rounding to -127...127.
    static let quantizeSource = """
        const uint row = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const device T* src = x + size_t(row) * K;
        device int8_t* dst = q + size_t(row) * K;
        threadgroup float scratch[8];
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        float peak = 0.0f;
        // ConvRot: one SIMD group rotates 256 consecutive features (H4 to the fourth Kronecker power, / 16)
        constexpr uint groups = ROTATE ? (K / 256 + 7) / 8 : 1;
        float4 rotated[groups * 2];
        if (ROTATE) {
          for (uint g = 0; g < groups; ++g) {
            const uint block = g * 8 + sg;
            float4 p[2];
            for (uint j = 0; j < 2; ++j) {
              float4 v = float4(0);
              if (block < uint(K / 256)) {
                const device T* at = src + block * 256 + j * 128 + lane * 4;
                v = float4(float(at[0]), float(at[1]), float(at[2]), float(at[3]));
              }
              v = (v.x + v.y + v.z + v.w) - 2.0f * v.wzyx;
              v = v + simd_shuffle_xor(v, 1) + simd_shuffle_xor(v, 2) - simd_shuffle_xor(v, 3);
              v = v + simd_shuffle_xor(v, 4) + simd_shuffle_xor(v, 8) - simd_shuffle_xor(v, 12);
              p[j] = v;
            }
            const float4 u = simd_shuffle_xor(p[0], 16), w = simd_shuffle_xor(p[1], 16);
            rotated[g * 2] = (p[0] + u + p[1] - w) * (1.0f / 16.0f);
            rotated[g * 2 + 1] = (p[1] + w + p[0] - u) * (1.0f / 16.0f);
            for (uint j = 0; j < 2; ++j) {
              const float4 v = fabs(rotated[g * 2 + j]);
              peak = max(peak, max(max(v.x, v.y), max(v.z, v.w)));
            }
          }
        } else {
          for (uint i = tid; i < uint(K); i += 256)
            peak = max(peak, fabs(float(src[i])));
        }
        peak = simd_max(peak);
        if (thread_index_in_simdgroup == 0)
          scratch[simdgroup_index_in_threadgroup] = peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        peak = 0.0f;
        for (uint i = 0; i < 8; ++i)
          peak = max(peak, scratch[i]);
        const float inverse = peak > 0.0f ? 127.0f / peak : 127.0f;
        if (tid == 0)
          s[row] = peak > 0.0f ? peak / 127.0f : 1.0f / 127.0f;
        if (ROTATE) {
          for (uint g = 0; g < groups; ++g) {
            const uint block = g * 8 + sg;
            if (block >= uint(K / 256)) break;
            for (uint j = 0; j < 2; ++j) {
              const int4 v = clamp(int4(rint(rotated[g * 2 + j] * inverse)), int4(-127), int4(127));
              *(device char4*)(dst + block * 256 + j * 128 + lane * 4) = char4(v);
            }
          }
        } else {
          for (uint i = tid; i < uint(K); i += 256)
            dst[i] = int8_t(clamp(int(rint(float(src[i]) * inverse)), -127, 127));
        }
        """

    static func matmulHeader(adding: Bool) -> String {
        let argument = adding ? "const device T* extra, " : ""
        let sum = adding ? " + extra[size_t(row + origin.y) * N + col + origin.x]" : ""
        return """
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

        // A 16x16 fragment has eight values per lane: four adjacent columns in each of two rows eight apart.
        // A SIMD group owns a 2x2 array of fragments.
        template <typename V>
        struct cs_tile { vec<V, 8> f[4]; };

        METAL_FUNC short2 cs_origin(ushort lane) {
          const short quad = lane >> 2;
          return short2(((quad & 2) | (lane & 1)) * 4, (quad & 4) | ((lane >> 1) & 3));
        }

        METAL_FUNC int8_t cs_byte(int8_t v) { return v; }
        METAL_FUNC int8_t cs_byte(uint8_t v) { return as_type<int8_t>(uint8_t(v ^ 0x80)); }  // MLX stores int8 + 128

        template <bool full_rows, bool full_k, int K, typename B>
        METAL_FUNC void cs_load(thread cs_tile<int8_t>& tile, const device B* src, short rows, short columns, short2 origin) {
          src += size_t(origin.y) * K + origin.x;
          #pragma clang loop unroll(full)
          for (short m = 0; m < 2; ++m) {
            #pragma clang loop unroll(full)
            for (short k = 0; k < 2; ++k) {
              #pragma clang loop unroll(full)
              for (short r = 0; r < 2; ++r) {
                const short row = m * 16 + r * 8;
                const bool inside = full_rows || row < rows - origin.y;
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; ++c) {
                  const short col = k * 16 + c;
                  tile.f[m * 2 + k][r * 4 + c] =
                      inside && (full_k || col < columns - origin.x) ? cs_byte(src[size_t(row) * K + col]) : int8_t(0);
                }
              }
            }
          }
        }

        METAL_FUNC void cs_multiply(thread cs_tile<int32_t>& acc, thread const cs_tile<int8_t>& a, thread const cs_tile<int8_t>& b) {
          constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(
              16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
          mpp::tensor_ops::matmul2d<descriptor, metal::execution_simdgroup> op;
          #pragma clang loop unroll(full)
          for (short m = 0; m < 2; ++m) {
            #pragma clang loop unroll(full)
            for (short k = 0; k < 2; ++k) {
              auto at = op.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
              auto bt = op.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
              auto ct = op.get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(at)>, metal::remove_addrspace_t<decltype(bt)>, int32_t>();
              #pragma clang loop unroll(full)
              for (short i = 0; i < 8; ++i) {
                at[i] = a.f[m * 2 + k][i];
                bt[i] = b.f[k][i];
                bt[8 + i] = b.f[2 + k][i];
                ct[i] = acc.f[m * 2][i];
                ct[8 + i] = acc.f[m * 2 + 1][i];
              }
              op.run(at, bt, ct);
              #pragma clang loop unroll(full)
              for (short i = 0; i < 8; ++i) {
                acc.f[m * 2][i] = ct[i];
                acc.f[m * 2 + 1][i] = ct[8 + i];
              }
            }
          }
        }

        template <bool full_m, bool full_n, typename T, int N, int K>
        METAL_FUNC void cs_block(const device int8_t* A, const device uint8_t* B, device T* C,
                                 \(argument)const device float* sa, const device float* sb, short rows, short columns, ushort lane) {
          const short2 origin = cs_origin(lane);
          cs_tile<int32_t> acc;
          #pragma clang loop unroll(full)
          for (short i = 0; i < 4; ++i) acc.f[i] = vec<int32_t, 8>(0);
          const bool output = rows > 0 && columns > 0;
          // All SIMD groups stay in step every 512 columns; empty edge groups take part in every barrier.
          #pragma clang loop unroll(disable)
          for (int block = 0; block < K / 512; ++block) {
            threadgroup_barrier(mem_flags::mem_none);
            if ((!full_m || !full_n) && !output) continue;
            #pragma clang loop unroll_count(2)
            for (int k = 0; k < 512; k += 32) {
              cs_tile<int8_t> a, b;
              cs_load<full_m, true, K>(a, A + k, rows, 32, origin);
              cs_load<full_n, true, K>(b, B + k, columns, 32, origin);
              cs_multiply(acc, a, b);
            }
            A += 512;
            B += 512;
          }
          if (!output) return;
          #pragma clang loop unroll(disable)
          for (int k = 0; k < K % 512; k += 32) {
            cs_tile<int8_t> a, b;
            const short left = min(32, K % 512 - k);
            cs_load<false, false, K>(a, A + k, rows, left, origin);
            cs_load<false, false, K>(b, B + k, columns, left, origin);
            cs_multiply(acc, a, b);
          }
          C += size_t(origin.y) * N + origin.x;
          #pragma clang loop unroll(full)
          for (short m = 0; m < 2; ++m) {
            #pragma clang loop unroll(full)
            for (short n = 0; n < 2; ++n) {
              #pragma clang loop unroll(full)
              for (short i = 0; i < 8; ++i) {
                const short row = m * 16 + (i / 4) * 8, col = n * 16 + i % 4;
                if ((full_m && full_n) || (row < rows - origin.y && col < columns - origin.x))
                  C[size_t(row) * N + col] = T(float(acc.f[m * 2 + n][i]) * sa[row + origin.y] * sb[col + origin.x])\(sum);
              }
            }
          }
        }
        """
    }

    /// Eight SIMD groups compute a 64x128 tile of the output.
    static func matmulSource(adding: Bool) -> String {
        let extra = adding ? "delta + size_t(row) * N + col, " : ""
        return """
        const int M = a_shape[0];
        const uint3 group = threadgroup_position_in_grid;
        const uint sg = simdgroup_index_in_threadgroup;
        const ushort lane = thread_index_in_simdgroup;
        const int row = int(group.y) * 64 + int(sg / 4) * 32;
        const int col = int(group.x) * 128 + int(sg % 4) * 32;
        const short rows = short(clamp(M - row, 0, 32)), columns = short(clamp(N - col, 0, 32));
        const device int8_t* A = a + size_t(row) * K;
        const device uint8_t* B = (const device uint8_t*)b + size_t(col) * K;
        device T* C = c + size_t(row) * N + col;
        const bool full_m = int(group.y) * 64 + 64 <= M, full_n = int(group.x) * 128 + 128 <= N;
        if (full_m) {
          if (full_n) cs_block<true, true, T, N, K>(A, B, C, \(extra)sa + row, sb + col, rows, columns, lane);
          else cs_block<true, false, T, N, K>(A, B, C, \(extra)sa + row, sb + col, rows, columns, lane);
        } else {
          if (full_n) cs_block<false, true, T, N, K>(A, B, C, \(extra)sa + row, sb + col, rows, columns, lane);
          else cs_block<false, false, T, N, K>(A, B, C, \(extra)sa + row, sb + col, rows, columns, lane);
        }
        """
    }
}
