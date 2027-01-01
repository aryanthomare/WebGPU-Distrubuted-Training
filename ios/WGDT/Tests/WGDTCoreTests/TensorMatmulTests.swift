import Foundation
import Metal
import Testing
@testable import WGDTCore

let shaders = try! ShaderSource.load(from: .directory(deviceDir))

/// torch's float32 -> bfloat16 (round to nearest, ties to even), as a float32.
func bf16(_ x: Float) -> Float {
  let u = x.bitPattern
  return Float(bitPattern: (u &+ 0x7fff &+ ((u >> 16) & 1)) & 0xffff0000)
}

func randoms(_ n: Int, _ seed: inout UInt64) -> [Float] {
  (0..<n).map { _ in seed = seed &* 6364136223846793005 &+ 1442695040888963407; return Float(seed >> 40) / Float(1 << 24) - 0.5 }
}

@Test func oddSizes() throws {
  let gpu = try GPU(), tm = try TensorMatmul(gpu: gpu, source: shaders)
  var seed: UInt64 = 7, bad: [String] = []
  for (M, K, N) in [(1, 1, 1), (3, 5, 7), (64, 16, 64), (65, 17, 130), (8, 1, 10), (130, 300, 65)] {
    for ta in [false, true] { for tb in [false, true] { for (bias, split) in [(false, 1), (false, 2), (false, 6), (true, 1)] {
      let B = M == 3 && !bias ? 2 : 1 // one batched (bmm) shape; addmm has no batch
      let a = randoms(B * M * K, &seed), b = randoms(B * K * N, &seed), c = randoms(N, &seed)
      let got = try tm.run(a: a, b: b, bias: bias ? c : nil, B: B, M: M, K: K, N: N, ta: ta, tb: tb, split: split)
      for q in 0..<B { for m in 0..<M { for n in 0..<N {
        var want = bias ? Double(c[n]) : 0
        for k in 0..<K {
          let x = ta ? a[q * M * K + k * M + m] : a[q * M * K + m * K + k], y = tb ? b[q * K * N + n * K + k] : b[q * K * N + k * N + n]
          want += Double(bf16(x)) * Double(bf16(y))
        }
        let g = (0..<split).reduce(0.0) { $0 + Double(got[(($1 * B + q) * M + m) * N + n]) }
        if !(abs(g - want) <= 1e-5 * (1 + abs(want))) { bad.append("M\(M) K\(K) N\(N) B\(B) ta\(ta) tb\(tb) bias\(bias) S\(split) [\(q),\(m),\(n)]: \(g) vs \(want)") }
      } } }
    } } }
  }
  #expect(Array(bad.prefix(5)) == [])
}

/// Partial tiles must not write past the output: a guard region after it stays as filled.
@Test func writesStayInsideTheOutput() throws {
  let gpu = try GPU(), tm = try TensorMatmul(gpu: gpu, source: shaders)
  var seed: UInt64 = 11, bad: [String] = []
  for (M, K, N, split) in [(3, 5, 7, 1), (65, 17, 130, 1), (130, 300, 65, 2), (8, 1, 10, 6), (1, 1, 1, 1)] {
    let data = { (x: [Float]) in x.withUnsafeBytes { Data($0) } }
    let outBytes = split * M * N * 4, guardBytes = 2 * 64 * 64 * 4
    let out = try gpu.buffer(bytes: outBytes + guardBytes)
    memset(out.contents(), 0x7f, out.length)
    try gpu.run(tm.dispatches(a: gpu.buffer(data(randoms(M * K, &seed))), ta: false, b: gpu.buffer(data(randoms(K * N, &seed))), tb: false,
                              bias: nil, biasShape: [], out: out, B: 1, M: M, K: K, N: N, split: split,
                              scratchA: gpu.buffer(bytes: M * K * 2), scratchB: gpu.buffer(bytes: K * N * 2), label: "guard", op: "mm"))
    let bytes = out.contents().bindMemory(to: UInt8.self, capacity: out.length)
    if let i = (outBytes..<out.length).first(where: { bytes[$0] != 0x7f }) { bad.append("M\(M) K\(K) N\(N) S\(split): byte \(i - outBytes) past the output written") }
  }
  #expect(bad == [])
}

@Test func conversionIsRNE() throws {
  let gpu = try GPU(), tm = try TensorMatmul(gpu: gpu, source: shaders)
  let x: [Float] = [1 + 0x1p-8, 1 + 3 * 0x1p-8, -(1 + 0x1p-8), 1 + 0x1p-8 + 0x1p-20, 0, -0.0, .infinity, 3.4e38]
  let bits = try tm.convert(x)
  #expect(bits == [0x3f80, 0x3f82, 0xbf80, 0x3f81, 0, 0x8000, 0x7f80, bf16(x[7]).bitPattern >> 16].map { UInt16($0) })
  #expect(try tm.convert([.nan]).first.map { $0 & 0x7fc0 == 0x7fc0 } == true) // stays a NaN
}

@Test func tensorMatmulSameBitsTwice() throws {
  let gpu = try GPU(), tm = try TensorMatmul(gpu: gpu, source: shaders)
  var seed: UInt64 = 3
  let a = randoms(130 * 300, &seed), b = randoms(300 * 65, &seed)
  let first = try tm.run(a: a, b: b, bias: nil, B: 1, M: 130, K: 300, N: 65, ta: false, tb: true, split: 2)
  let again = try tm.run(a: a, b: b, bias: nil, B: 1, M: 130, K: 300, N: 65, ta: false, tb: true, split: 2)
  #expect(first.map(\.bitPattern) == again.map(\.bitPattern))
}

@Test(arguments: ["spiral_mlp_bf16", "gpt_tiny_adamw_bf16"])
func bf16FixturesMatchM3(_ name: String) async throws {
  let f = try Fixture(name)
  let rt = try await Runtime.load(ir: f.ir, kernels: JSKernels(source: .directory(deviceDir)), gpu: GPU(),
                                  options: RuntimeOptions(matmul: "tiled", matmulInputs: .bfloat16, tensorShaders: shaders))
  defer { rt.destroy() }
  #expect(rt.matmulInputs == .bfloat16 && rt.tensorMatmuls > 0)
  try await rt.setWeights(f.weights)
  var losses = try await rt.runChunk(f.sets["probe"]!, hyper: f.hyper).losses
  losses += try await rt.runChunk(f.sets["chunk"]!, hyper: f.hyper).losses
  var bad: [String] = []
  verifyClose(losses, f.losses, "losses", &bad)
  // weights as the host checks a device's round (docs/assumptions.md, "Live verification"): AdamW turns float
  // differences into steps, most visibly on the key biases, whose gradient is zero in exact arithmetic
  let got = try await rt.readWeights(nil), start = f.sets["weights"]!
  var num = 0.0, den = 0.0
  for (n, w) in f.sets["after_chunk"]! {
    let g = got[n]!.float32Values(), v = w.float32Values(), s0 = start[n]!.float32Values()
    for i in v.indices { num += pow(Double(g[i] - v[i]), 2); den += pow(Double(v[i] - s0[i]), 2) }
  }
  let err = (num / den).squareRoot()
  print("\(name) bf16: ||gpu - m3|| / ||m3 - start|| = \(err)")
  #expect(err <= 0.05) // round_tolerance
  #expect(bad == [])
}

@Test func tensorOpsThatDontCompileFallBackToFloat32() async throws {
  let f = try Fixture("spiral_mlp")
  let rt = try await Runtime.load(ir: f.ir, kernels: JSKernels(source: .directory(deviceDir)), gpu: GPU(),
                                  options: RuntimeOptions(matmul: "tiled", matmulInputs: .bfloat16, tensorShaders: "not metal"))
  defer { rt.destroy() }
  #expect(rt.matmulInputs == .float32 && rt.tensorOpsError != nil && rt.tensorMatmuls == 0)
}

@Test func matmulsOnTensorOpsTakeNoPartInTheKernelChoice() async throws {
  let f = try Fixture("gpt_tiny_adamw")
  for (source, chosen) in [(shaders, false), ("not metal", true)] { // no tensor ops: float32, so the kernels are timed
    let rt = try await Runtime.load(ir: f.ir, kernels: JSKernels(source: .directory(deviceDir)), gpu: GPU(),
                                    options: RuntimeOptions(matmul: "auto", matmulInputs: .bfloat16, tensorShaders: source))
    defer { rt.destroy() }
    #expect((rt.matmulChoice != nil) == chosen)
  }
}
