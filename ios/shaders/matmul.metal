// bfloat16-input matmuls for the iPhone app (M12, ios/WGDT TensorMatmul.swift), on Metal 4 tensor ops: matmul2d
// reaches the GPU's neural accelerators on A19/A20-class iPhones (docs/benchmarks.md). Served by the host at
// /ios/shaders/matmul.metal and compiled by the app at load time (MSL 4.0), so a change here needs no reinstall.
// Inputs are rounded to bfloat16 as torch's Tensor.to(torch.bfloat16) does (M3 emulates it, host/interp/run.py);
// sums and outputs are float32.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// float32 -> bfloat16 bits, round to nearest, ties to even; a NaN becomes 0x7FC0 (torch's round_to_nearest_even)
inline ushort to_bf16(float x) {
  uint u = as_type<uint>(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return ushort(0x7fc0u);
  return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// dst[q, r, c] (rows x cols, row-major) = bf16(src[q, r, c]), or with t the source stored as [q, cols, rows]
struct Convert { uint rows, cols, batch, t; };
kernel void convert_bf16(device const float* src [[buffer(0)]], device ushort* dst [[buffer(1)]],
                         constant Convert& p [[buffer(2)]], uint3 gid [[thread_position_in_grid]]) {
  uint c = gid.x, r = gid.y, q = gid.z;
  if (c >= p.cols || r >= p.rows || q >= p.batch) return;
  uint base = q * p.rows * p.cols;
  dst[base + r * p.cols + c] = to_bf16(p.t != 0 ? src[base + c * p.rows + r] : src[base + r * p.cols + c]);
}

// c[s, q, M, N] = a[q, M, k0:k1] @ b[q, k0:k1, N], k0 = s * chunk, k1 = min(K, k0 + chunk) (split-K: s < S; else
// S = 1 and chunk = K). One 64x64 output tile per threadgroup of 4 simdgroups; grid (ceil(N/64), ceil(M/64), S * batch).
struct MM { int M, N, K, batch, chunk; };
kernel void mm_bf16(device bfloat* a [[buffer(0)]], device bfloat* b [[buffer(1)]], device float* c [[buffer(2)]],
                    constant MM& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]]) {
  int q = int(tg.z) % p.batch, s = int(tg.z) / p.batch;
  int k0 = s * p.chunk, k1 = min(p.K, k0 + p.chunk);
  device float* cq = c + (long(s) * p.batch + q) * p.M * p.N;
  if (k1 <= k0) { // an empty K range (more splits than K): this tile of the partial sum is zero
    for (int i = int(t); i < 64 * 64; i += 128) {
      int m = int(tg.y) * 64 + i / 64, n = int(tg.x) * 64 + i % 64;
      if (m < p.M && n < p.N) cq[m * p.N + n] = 0;
    }
    return;
  }
  // a tensor's first extent is its fastest (column) index
  auto A = tensor(a + long(q) * p.M * p.K + k0, dextents<int32_t, 2>(k1 - k0, p.M), array<int32_t, 2>{1, p.K});
  auto B = tensor(b + long(q) * p.K * p.N + long(k0) * p.N, dextents<int32_t, 2>(p.N, k1 - k0), array<int32_t, 2>{1, p.N});
  auto C = tensor(cq, dextents<int32_t, 2>(p.N, p.M), array<int32_t, 2>{1, p.N});
  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = A.slice(0, int(tg.y) * 64); // run takes lvalues
  auto mB = B.slice(int(tg.x) * 64, 0);
  auto mC = C.slice(int(tg.x) * 64, int(tg.y) * 64);
  op.run(mA, mB, mC);
}

// addmm: c[m, n] += bias[m * sm + n * sn] (the bias broadcast to [M, N])
struct Bias { uint M, N, sm, sn; };
kernel void add_bias(device float* c [[buffer(0)]], device const float* bias [[buffer(1)]], constant Bias& p [[buffer(2)]],
                     uint2 gid [[thread_position_in_grid]]) {
  uint n = gid.x, m = gid.y;
  if (m < p.M && n < p.N) c[m * p.N + n] += bias[m * p.sm + n * p.sn];
}
