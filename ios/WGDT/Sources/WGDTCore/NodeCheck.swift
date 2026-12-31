import Foundation
import Metal

public struct Mismatch: Codable, Sendable {
  public let node: String
  public let error: Double // |got - want| at the first mismatch; -1 when the node did not run
  public let message: String
}

/// device/tests/compare.js compareTensors: ints and bools exact; float32 within 1e-5 + 1e-5 * |want|, finite where want is.
func compareTensors(_ got: Tensor, _ want: Tensor, _ label: String) -> (Double, String)? {
  if got.shape != want.shape { return (-1, "\(label): shape \(got.shape) != \(want.shape)") }
  if got.dtype != want.dtype { return (-1, "\(label): dtype \(got.dtype) != \(want.dtype)") }
  if got.data.count != want.data.count { return (-1, "\(label): length \(got.data.count) != \(want.data.count)") }
  if want.dtype == "float32" {
    let g = got.float32Values(), w = want.float32Values()
    for i in w.indices {
      let ok = w[i].isFinite ? g[i].isFinite && abs(g[i] - w[i]) <= 1e-5 + 1e-5 * abs(w[i])
                             : (g[i] == w[i] || (g[i].isNaN && w[i].isNaN))
      if !ok { let d = Double(abs(g[i] - w[i])); return (d.isFinite ? d : -1, "\(label)[\(i)]: got \(g[i]), want \(w[i])") }
    }
    return nil
  }
  let size = TensorSet.elementBytes[want.dtype]!, g = [UInt8](got.data), w = [UInt8](want.data)
  for i in 0..<(w.count / size) where g[(i * size)..<((i + 1) * size)] != w[(i * size)..<((i + 1) * size)] {
    let value = { (b: [UInt8]) in size == 1 ? "\(b[i])" : "\(b[(i * size)..<((i + 1) * size)].reversed().reduce(0) { $0 << 8 | Int64($1) })" }
    return (-1, "\(label)[\(i)]: got \(value(g)), want \(value(w))")
  }
  return nil
}

private let probeOf = ["spiral_mlp": "spiral_probe", "mnist_mlp": "mnist_probe"]

/// Every node of fixtures/ir/<name>/graph.json on the GPU, on M3's recorded probe step (fixtures/kernels/<probe>/env.wgts),
/// each output compared with M3's, as device/tests/cases.js runRealNodes does. Returns the node count and the mismatches.
public func checkFamily(fixtureDir: URL, kernels: JSKernels, gpu: GPU, matmul: String) throws -> (count: Int, mismatches: [Mismatch]) {
  let name = fixtureDir.lastPathComponent
  let probe = fixtureDir.deletingLastPathComponent().deletingLastPathComponent()
    .appendingPathComponent("kernels/\(probeOf[name] ?? name + "_probe")/env.wgts")
  let env = try TensorSet.decode(Data(contentsOf: probe))
  let graph = try kernels.generateNodes(irJSON: Data(contentsOf: fixtureDir.appendingPathComponent("graph.json")), matmul: matmul)
  var mismatches: [Mismatch] = []
  for node in graph.nodes {
    do {
      guard let parts = node.parts else { throw GPUError(message: node.error ?? "no parts") }
      var results: [String: Tensor] = [:]
      for part in parts {
        let meta = part.scratch ?? graph.metas[part.out]!
        let bytes = part.numel * TensorSet.elementBytes[meta.dtype]!
        if part.numel == 0 { results[part.out] = Tensor(dtype: meta.dtype, shape: meta.shape, data: Data()); continue }
        let ins = try part.refs.map { r in
          guard let t = results[r] ?? env[r] else { throw GPUError(message: "node \(node.name): missing input \(r)") }
          return try gpu.buffer(t.data)
        }
        let out = try gpu.buffer(bytes: bytes)
        if let begun = results[part.out] ?? env[part.out] { // as runPart: a value an earlier part began (or M3's, overwritten)
          begun.data.withUnsafeBytes { if let p = $0.baseAddress { out.contents().copyMemory(from: p, byteCount: min(begun.data.count, out.length)) } }
        }
        let kernel = try Naga.translate(part.code, buffers: ins.count + 1)
        let buffers = ins + [out]
        let w = part.workgroups + [1, 1]
        try gpu.run([Dispatch(pipeline: gpu.compile(kernel), buffers: buffers, sizes: gpu.sizes(kernel, buffers),
                              grid: MTLSize(width: w[0], height: w[1], depth: w[2]), group: kernel.workgroup, label: node.name, op: node.op, threadgroup: kernel.threadgroup)])
        results[part.out] = Tensor(dtype: meta.dtype, shape: meta.shape, data: Data(bytes: out.contents(), count: bytes))
      }
      for value in node.outs?.compactMap({ $0 }) ?? [node.name] {
        guard let want = env[value], let got = results[value] else { throw GPUError(message: "\(value): no value to compare") }
        if let (error, message) = compareTensors(got, want, "\(value) (\(node.op))") {
          mismatches.append(Mismatch(node: node.name, error: error, message: message))
        }
      }
    } catch {
      let first = "\(error)".split(separator: "\n").first.map(String.init) ?? ""
      mismatches.append(Mismatch(node: node.name, error: -1, message: "\(node.name) (\(node.op)): \(first)"))
    }
  }
  return (graph.nodes.count, mismatches)
}
