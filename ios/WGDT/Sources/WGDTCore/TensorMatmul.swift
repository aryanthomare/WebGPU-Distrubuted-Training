import Foundation
import Metal

/// The tensor-op matmul shaders (ios/shaders/matmul.metal): from the device folder's repo, or from the host.
public enum ShaderSource {
  public static func load(from source: ModuleSource) throws -> String {
    switch source {
    case .directory(let device):
      try String(contentsOf: device.deletingLastPathComponent().appendingPathComponent("ios/shaders/matmul.metal"), encoding: .utf8)
    case .files(let files):
      try files["../ios/shaders/matmul.metal"] ?? { throw JSError(message: "ios/shaders/matmul.metal: not fetched from the host") }()
    }
  }
}

/// bfloat16-input matmuls on Metal 4 tensor ops (matmul.metal): each operand converted to bfloat16 (RNE) in plain
/// row-major layout (a transposed operand is transposed on the way), then matmul2d with float32 sums, then the bias.
public final class TensorMatmul {
  let gpu: GPU
  let convertPipeline, mmPipeline, biasPipeline: MTLComputePipelineState

  /// Throws when the tensor ops don't compile here (no Metal 4): the runtime then runs matmuls in float32.
  public init(gpu: GPU, source: String) throws {
    self.gpu = gpu
    let options = MTLCompileOptions()
    options.languageVersion = MTLLanguageVersion(rawValue: 4 << 16) ?? .version3_2 // MSL 4.0: tensor ops
    options.mathMode = .safe
    let library = try gpu.device.makeLibrary(source: source, options: options)
    let pipeline = { (name: String) throws -> MTLComputePipelineState in
      guard let f = library.makeFunction(name: name) else { throw GPUError(message: "matmul.metal has no \(name)") }
      return try gpu.device.makeComputePipelineState(function: f)
    }
    convertPipeline = try pipeline("convert_bf16")
    mmPipeline = try pipeline("mm_bf16")
    biasPipeline = try pipeline("add_bias")
  }

  private func params<T>(_ value: T) throws -> MTLBuffer {
    try gpu.buffer(withUnsafeBytes(of: value) { Data($0) })
  }

  /// The dispatches of out[S, (B,) M, N] = (bias +) a @ b; `a` is [B, M, K] (or [B, K, M] with ta), `b` [B, K, N]
  /// (or [B, N, K] with tb); `scratchA` / `scratchB` hold at least B*M*K / B*K*N bfloat16 values.
  func dispatches(a: MTLBuffer, ta: Bool, b: MTLBuffer, tb: Bool, bias: MTLBuffer?, biasShape: [Int], out: MTLBuffer,
                  B: Int, M: Int, K: Int, N: Int, split: Int, scratchA: MTLBuffer, scratchB: MTLBuffer, label: String, op: String) throws -> [Dispatch] {
    let group = MTLSize(width: 16, height: 16, depth: 1)
    let grid = { (cols: Int, rows: Int, depth: Int) in MTLSize(width: (cols + 15) / 16, height: (rows + 15) / 16, depth: depth) }
    var out_: [Dispatch] = [
      Dispatch(pipeline: convertPipeline, buffers: [a, scratchA], sizes: try params(SIMD4<UInt32>(UInt32(M), UInt32(K), UInt32(B), ta ? 1 : 0)),
               grid: grid(K, M, B), group: group, label: label, op: op),
      Dispatch(pipeline: convertPipeline, buffers: [b, scratchB], sizes: try params(SIMD4<UInt32>(UInt32(K), UInt32(N), UInt32(B), tb ? 1 : 0)),
               grid: grid(N, K, B), group: group, label: label, op: op),
      Dispatch(pipeline: mmPipeline, buffers: [scratchA, scratchB, out],
               sizes: try params((Int32(M), Int32(N), Int32(K), Int32(B), Int32((K + split - 1) / split))),
               grid: MTLSize(width: (N + 63) / 64, height: (M + 63) / 64, depth: split * B), group: MTLSize(width: 128, height: 1, depth: 1),
               label: label, op: op),
    ]
    if let bias {
      let s = Array(repeating: 1, count: max(0, 2 - biasShape.count)) + biasShape.suffix(2)
      out_.append(Dispatch(pipeline: biasPipeline, buffers: [out, bias],
                           sizes: try params(SIMD4<UInt32>(UInt32(M), UInt32(N), s[0] == 1 ? 0 : UInt32(s[1]), s[1] == 1 ? 0 : 1)),
                           grid: grid(N, M, 1), group: group, label: label, op: op))
    }
    return out_
  }

  /// Tests: one matmul on the GPU; returns out[S, B, M, N] (split-K partial sums).
  func run(a: [Float], b: [Float], bias: [Float]?, B: Int, M: Int, K: Int, N: Int, ta: Bool, tb: Bool, split: Int) throws -> [Float] {
    let data = { (x: [Float]) in x.withUnsafeBytes { Data($0) } }
    let out = try gpu.buffer(bytes: split * B * M * N * 4)
    try gpu.run(dispatches(a: gpu.buffer(data(a)), ta: ta, b: gpu.buffer(data(b)), tb: tb, bias: bias.map { try gpu.buffer(data($0)) },
                           biasShape: bias.map { [$0.count] } ?? [], out: out, B: B, M: M, K: K, N: N, split: split,
                           scratchA: gpu.buffer(bytes: B * M * K * 2), scratchB: gpu.buffer(bytes: B * K * N * 2), label: "test", op: "mm"))
    return Array(UnsafeBufferPointer(start: out.contents().bindMemory(to: Float.self, capacity: split * B * M * N), count: split * B * M * N))
  }

  /// Tests: the bfloat16 bits of each value, as the conversion kernel rounds them.
  func convert(_ x: [Float]) throws -> [UInt16] {
    let dst = try gpu.buffer(bytes: x.count * 2)
    try gpu.run([Dispatch(pipeline: convertPipeline, buffers: [gpu.buffer(x.withUnsafeBytes { Data($0) }), dst],
                          sizes: params(SIMD4<UInt32>(1, UInt32(x.count), 1, 0)), grid: MTLSize(width: (x.count + 15) / 16, height: 1, depth: 1),
                          group: MTLSize(width: 16, height: 16, depth: 1), label: "test", op: "convert")])
    return Array(UnsafeBufferPointer(start: dst.contents().bindMemory(to: UInt16.self, capacity: x.count), count: x.count))
  }
}
