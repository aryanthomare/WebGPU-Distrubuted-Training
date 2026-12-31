import CryptoKit
import Foundation
import Metal

/// The host's bench queue (host/coordinator/bench_queue.py) and the files a job needs. HostConnection; tests use a fake.
public protocol TestHost: Sendable {
  /// The next job queued for this device, nil when none is.
  func next() async throws -> JSONValue?
  func post(_ result: JSONValue) async throws
  /// A file the host serves, by its path (fixtures/bench/x.json); throws with the HTTP status when it can't.
  func file(_ path: String) async throws -> Data
  /// The device code and shaders as the host has them now.
  func modules() async throws -> ModuleSource
}

struct TestJobError: Error, CustomStringConvertible { let description: String }

/// Test mode (M12): jobs this PC queues for `"device": "wgdt-ios"`, run with the code and fixtures the host has when
/// each job starts, so nothing needs a reinstall. Kinds (`kind`, default bench): bench, check, matmul, msl
/// (docs/superpowers/plans/2026-12-31-iphone-app.md, Task 12). A failed job posts `{ job, error }`; the next one runs.
public actor TestAgent {
  let host: TestHost, gpu: GPU, poll: Duration, log: @Sendable (String) -> Void

  public init(host: TestHost, gpu: GPU, poll: Duration = .seconds(2), log: @escaping @Sendable (String) -> Void = { _ in }) {
    self.host = host
    self.gpu = gpu
    self.poll = poll
    self.log = log
  }

  /// Poll every `poll` until cancelled.
  public func run() async {
    while !Task.isCancelled {
      if !(await step()) { try? await Task.sleep(for: poll) }
    }
  }

  /// Run the next queued job and post its result; false when none was queued (or the queue can't be reached).
  public func step() async -> Bool {
    let job: JSONValue
    do {
      guard let next = try await host.next() else { return false }
      job = next
    } catch {
      log("bench/next: \(error)")
      return false
    }
    var result: [String: JSONValue]
    do { result = try await perform(job) } catch { result = ["error": .string(Self.message(error))] }
    result["job"] = job
    log("job \(job["id"]?.jsonText ?? "?") \(job["kind"]?.string ?? "bench") \(job["graph"]?.string ?? ""): "
        + (result["error"]?.string.map { "error: \($0)" } ?? "done"))
    do { try await host.post(.object(result)) } catch { log("bench/result: \(error)") }
    return true
  }

  /// Metal's errors carry the compiler's output in their localized description; ours describe themselves.
  static func message(_ error: Error) -> String {
    let ns = error as NSError
    return ns.domain.hasPrefix("MTL") || ns.domain.hasPrefix("AGX") ? ns.localizedDescription : "\(error)"
  }

  private func perform(_ job: JSONValue) async throws -> [String: JSONValue] {
    let kind = job["kind"]?.string ?? "bench"
    if kind == "msl" { return try msl(job) }
    let modules = try await host.modules()
    let kernels = try JSKernels(source: modules)
    let shaders = try? ShaderSource.load(from: modules)
    switch kind {
    case "bench": return try await bench(job, kernels, shaders)
    case "check": return try await check(job, kernels, shaders)
    case "matmul": return try matmul(job, kernels, shaders)
    default: throw TestJobError(description: "unknown job kind \"\(kind)\" (bench, check, matmul or msl)")
    }
  }

  /// A job's `matmul`: a kernel (tiled, reg8, auto), or "bfloat16" for the tensor ops.
  static func options(_ matmul: String, _ shaders: String?) -> RuntimeOptions {
    matmul == "bfloat16" ? RuntimeOptions(matmul: "tiled", matmulInputs: .bfloat16, tensorShaders: shaders)
      : RuntimeOptions(matmul: matmul, tensorShaders: shaders)
  }

  // MARK: bench (device/bench/page.js bench)

  private func bench(_ job: JSONValue, _ kernels: JSKernels, _ shaders: String?) async throws -> [String: JSONValue] {
    let graph = job["graph"]?.string ?? ""
    let ir: Data
    do { ir = try await host.file("fixtures/bench/\(graph)") } catch {
      throw TestJobError(description: "graph \"\(graph)\": \(error) (make it on the host: python -m scripts.make_bench)")
    }
    let steps = job["steps"]?.int ?? 4
    let t0 = Date()
    let rt = try await Runtime.load(ir: ir, kernels: kernels, gpu: gpu, options: Self.options(job["matmul"]?.string ?? "auto", shaders))
    let loadMs = Date().timeIntervalSince(t0) * 1000
    defer { rt.destroy() }
    let doc = try JSONDecoder().decode(JSONValue.self, from: ir), nodes = doc["nodes"]?.array ?? [], shapes = Self.shapes(doc)
    let classes = nodes.first { $0["op"] == "aten._log_softmax.default" }?["out"]?["shape"]?.array?.last?.int ?? 2
    var rng = SystemRandomNumberGenerator()
    var weights: [String: Tensor] = [:]
    for p in rt.params { weights[p.state_dict!] = Self.random(p.dtype, p.shape, classes: 2, fill: nil, &rng) }
    for c in rt.consts { // masks are ones; indices are spread over the rows they pick from
      let rows = c.dtype == "int64" ? Self.indexedRows(doc, shapes, c.name) : 1
      weights[c.state_dict!] = Self.random(c.dtype, c.shape, classes: rows, fill: rows > 1 ? nil : 1, &rng)
    }
    try await rt.setWeights(weights)
    let b = rt.header.batch_size
    let chunk = { (n: Int, rng: inout SystemRandomNumberGenerator) -> [String: Tensor] in
      var out: [String: Tensor] = [:]
      for i in rt.batchInputs { out[i.batch_name!] = Self.random(i.dtype, [n * b] + i.shape.dropFirst(), classes: classes, fill: nil, &rng) }
      return out
    }
    let hyper = Dictionary(rt.hyperInputs.map { ($0.hyper_name!, 0.01) }, uniquingKeysWith: { a, _ in a })
    _ = try await rt.runChunk(chunk(1, &rng), hyper: hyper) // warm-up
    let r = try await rt.runChunk(chunk(steps, &rng), hyper: hyper)
    let stepMs = r.gpuMs / Double(r.steps)
    // 2*M*K*N per matmul (times B for bmm)
    let first = ["aten.mm.default": 0, "aten.addmm.default": 1, "aten.bmm.default": 0]
    var flops = 0.0
    for n in nodes {
      guard let op = n["op"]?.string, let at = first[op], let ref = n["args"]?[at]?["ref"]?.string, let k = shapes[ref]?.last,
            let out = n["out"]?["shape"]?.array?.compactMap(\.int) else { continue }
      flops += 2 * Double(out.reduce(1, *) * k)
    }
    let c = rt.matmulChoice
    return ["stepMs": .number(stepMs), "gflops": .number(flops / (stepMs / 1000) / 1e9), "flops": .number(flops),
            "kernels": .number(Double(rt.steps.count)), "loadMs": .number(loadMs), "plannedBytes": .number(Double(rt.plannedBytes)),
            "byOp": .array(try timeByOp(rt)), "losses": .array(r.losses.map { .number(Double($0)) }),
            "matmulInputs": .string(rt.matmulInputs.rawValue),
            "matmulChoice": c.map { ["kernel": .string($0.kernel), "tiled_ms": $0.tiledMs.map { .number($0) } ?? .null,
                                     "reg8_ms": $0.reg8Ms.map { .number($0) } ?? .null, "remembered": .bool($0.remembered)] } ?? .null]
  }

  /// page.js timeByOp: a step's kernels grouped by short op name (those that write a param or optimizer state as the
  /// optimizer), each group timed alone; largest first.
  private func timeByOp(_ rt: Runtime) throws -> [JSONValue] {
    let updates = Set(rt.header.outputs.filter { $0.role == "param" || $0.role == "state" }.map(\.ref))
    var order: [String] = [], groups: [String: [Dispatch]] = [:]
    for d in rt.steps {
      let key = updates.contains(d.label) ? "optimizer (writes params/state)"
        : d.op.replacingOccurrences(of: #"^aten\."#, with: "", options: .regularExpression)
          .replacingOccurrences(of: #"\.(default|Tensor|Scalar|int|dims)$"#, with: "", options: .regularExpression)
      if groups[key] == nil { order.append(key) }
      groups[key, default: []].append(d)
    }
    let rows = try order.map { key -> (String, Int, Double) in
      let g = groups[key]!
      return (key, g.count, try gpu.time(g, target: 50, limit: 8192))
    }
    return rows.sorted { $0.2 > $1.2 }.map { ["op": .string($0.0), "n": .number(Double($0.1)), "ms": .number($0.2)] }
  }

  static func ints(_ v: JSONValue?) -> [Int] { v?.array?.compactMap(\.int) ?? [] }

  /// Every value's shape: the graph's inputs and nodes' outputs.
  static func shapes(_ ir: JSONValue) -> [String: [Int]] {
    var out: [String: [Int]] = [:]
    for i in ir["inputs"]?.array ?? [] { if let n = i["name"]?.string { out[n] = ints(i["shape"]) } }
    for n in ir["nodes"]?.array ?? [] {
      if let name = n["name"]?.string, let o = n["out"] { out[name] = ints(o["shape"]) }
      for o in n["outs"]?.array ?? [] { if let name = o["name"]?.string { out[name] = ints(o["shape"]) } }
    }
    return out
  }

  static func refs(_ v: JSONValue?) -> [String] {
    switch v {
    case .object(let o)?: if case .string(let r)? = o["ref"] { [r] } else { [] }
    case .array(let a)?: a.flatMap { refs($0) }
    default: []
    }
  }

  // op -> [position of its index tensor, position of the tensor whose rows it picks, position of the dim (none: 0)]
  static let indexed: [String: [Int]] = ["aten.embedding.default": [1, 0], "aten.index_put.default": [1, 0],
    "aten.gather.default": [2, 0, 1], "aten.scatter.value": [2, 0, 1], "aten.scatter.src": [2, 0, 1],
    "aten.scatter_add.default": [2, 0, 1], "aten.scatter_reduce.two": [2, 0, 1]]

  /// page.js indexedRows: how many rows the integer constant `name` picks from, followed through integer nodes to
  /// where it is used as an index; 1 if it never is.
  static func indexedRows(_ ir: JSONValue, _ shapes: [String: [Int]], _ name: String) -> Int {
    var from: Set = [name]
    for n in ir["nodes"]?.array ?? [] {
      let args = n["args"]?.array ?? []
      if let spec = indexed[n["op"]?.string ?? ""], args.count > spec[0], refs(args[spec[0]]).contains(where: from.contains),
         let shape = args[spec[1]]["ref"]?.string.flatMap({ shapes[$0] }), !shape.isEmpty {
        let d = spec.count > 2 ? args[spec[2]].int ?? 0 : 0
        return shape[d < 0 ? shape.count + d : d]
      }
      if n["out"]?["dtype"] == "int64", refs(n["args"]).contains(where: from.contains), let out = n["name"]?.string { from.insert(out) }
    }
    return 1
  }

  /// page.js randomTensor: float32 uniform in ±0.02, integers in [0, classes), or every value `fill`.
  static func random(_ dtype: String, _ shape: [Int], classes: Int, fill: Int?, _ rng: inout SystemRandomNumberGenerator) -> Tensor {
    let n = shape.reduce(1, *)
    let data: Data
    if dtype == "float32" {
      data = (0..<n).map { _ in fill.map(Float.init) ?? Float.random(in: -0.02..<0.02, using: &rng) }.withUnsafeBytes { Data($0) }
    } else if TensorSet.elementBytes[dtype] == 1 {
      data = Data((0..<n).map { _ in UInt8(truncatingIfNeeded: fill ?? Int.random(in: 0..<max(1, classes), using: &rng)) })
    } else {
      data = (0..<n).map { _ in Int32(fill ?? Int.random(in: 0..<max(1, classes), using: &rng)) }.withUnsafeBytes { Data($0) }
    }
    return Tensor(dtype: dtype, shape: shape, data: data)
  }

  // MARK: check

  /// A kernel family (`ops_*`, `*_zoo`: each node on the GPU against M3's values) or a runtime fixture (probe, then
  /// the chunk, against M3's losses and weights): device/tests/cases.js on this device.
  private func check(_ job: JSONValue, _ kernels: JSKernels, _ shaders: String?) async throws -> [String: JSONValue] {
    let name = job["fixture"]?.string ?? "", matmul = job["matmul"]?.string ?? "tiled"
    let get = { (path: String) in try await self.host.file("fixtures/\(path)") }
    if name.hasPrefix("ops_") || name.hasSuffix("_zoo") {
      guard matmul == "tiled" || matmul == "reg8" else { throw TestJobError(description: "a family check runs tiled or reg8, not \(matmul)") }
      let dir = FileManager.default.temporaryDirectory.appendingPathComponent("wgdt-check-\(UUID().uuidString)")
      defer { try? FileManager.default.removeItem(at: dir) }
      let probe = probeOf[name] ?? name + "_probe"
      for (path, file) in [("ir/\(name)", "graph.json"), ("kernels/\(probe)", "env.wgts")] {
        let folder = dir.appendingPathComponent(path)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try await get("\(path)/\(file)").write(to: folder.appendingPathComponent(file))
      }
      let (count, mismatches) = try checkFamily(fixtureDir: dir.appendingPathComponent("ir/\(name)"), kernels: kernels, gpu: gpu, matmul: matmul)
      return ["fixture": .string(name), "nodes": .number(Double(count)),
              "mismatches": .array(mismatches.map { ["node": .string($0.node), "error": .number($0.error), "message": .string($0.message)] })]
    }
    let set = { (file: String) in try TensorSet.decode(await get("ir/\(name)/\(file).wgts")) }
    let ir = try await get("ir/\(name)/graph.json")
    let expected = try JSONDecoder().decode(JSONValue.self, from: await get("ir/\(name)/expected.json"))
    var weights = try await set("weights")
    if let consts = try? await set("consts") { weights.merge(consts) { a, _ in a } }
    let rt = try await Runtime.load(ir: ir, kernels: kernels, gpu: gpu, options: Self.options(matmul, shaders))
    defer { rt.destroy() }
    try await rt.setWeights(weights)
    var hyper = ["lr": expected["lr"]?.double ?? 0]
    if let seed = expected["seed"]?.double { hyper["seed"] = seed }
    let losses = try await rt.runChunk(set("probe"), hyper: hyper).losses + rt.runChunk(set("chunk"), hyper: hyper).losses
    var bad: [String] = []
    let close = { (got: [Float], want: [Double], label: String) in
      guard got.count == want.count else { bad.append("\(label): length \(got.count) != \(want.count)"); return }
      if let i = want.indices.first(where: { !(abs(Double(got[$0]) - want[$0]) <= 1e-4 * (1 + abs(want[$0]))) }) {
        bad.append("\(label)[\(i)]: got \(got[i]), want \(want[i])")
      }
    }
    close(losses, [expected["probe_loss"]?.double ?? .nan] + (expected["chunk_losses"]?.array?.compactMap(\.double) ?? []), "losses")
    let got = try await rt.readWeights(nil)
    for (n, w) in try await set("after_chunk") {
      if let g = got[n] { close(g.float32Values(), w.float32Values().map(Double.init), "after_chunk \(n)") } else { bad.append("after_chunk \(n): missing") }
    }
    return ["fixture": .string(name), "scenario": "probe+chunk", "mismatches": .array(bad.map { .string($0) })]
  }

  /// Run `dispatches` for 300 ms (autotune.js WARM_MS): an idle GPU runs at a low clock, which made a tiled matmul look
  /// several times slower than it is. Returns the repetitions that take about 50 ms (at most 4096).
  private func warmUp(_ dispatches: [Dispatch]) throws -> Int {
    let start = Date()
    var reps = 1
    while Date().timeIntervalSince(start) < 0.3 {
      if try gpu.time(dispatches, reps: reps) * Double(reps) < 50 && reps < 4096 { reps *= 2 }
    }
    return reps
  }

  // MARK: matmul (device/tests/cases.js matmulTiming)

  private func matmul(_ job: JSONValue, _ kernels: JSKernels, _ shaders: String?) throws -> [String: JSONValue] {
    guard let M = job["M"]?.int, let K = job["K"]?.int, let N = job["N"]?.int, M > 0, K > 0, N > 0 else {
      throw TestJobError(description: "a matmul job needs M, K and N")
    }
    let kernel = job["kernel"]?.string ?? "tiled", split = job["split"]?.int ?? 1
    var seed: UInt32 = 12345
    let rand = { (n: Int) -> [Float] in (0..<n).map { _ in
      seed = seed &* 1664525 &+ 1013904223
      return Float(Double(seed) / 4294967296 - 0.5)
    } }
    let a = rand(M * K), b = rand(K * N)
    let data = { (x: [Float]) in x.withUnsafeBytes { Data($0) } }
    let (ab, bb, out) = (try gpu.buffer(data(a)), try gpu.buffer(data(b)), try gpu.buffer(bytes: 4 * split * M * N))
    let dispatches: [Dispatch]
    if kernel == "bfloat16" {
      guard let shaders else { throw TestJobError(description: "ios/shaders/matmul.metal: not served by the host") }
      dispatches = try TensorMatmul(gpu: gpu, source: shaders).dispatches(
        a: ab, ta: false, b: bb, tb: false, bias: nil, biasShape: [], out: out, B: 1, M: M, K: K, N: N, split: split,
        scratchA: gpu.buffer(bytes: M * K * 2), scratchB: gpu.buffer(bytes: K * N * 2), label: "mat", op: "aten.mm.default")
    } else {
      let shape: JSONValue = .array((split > 1 ? [split, M, N] : [M, N]).map { .number(Double($0)) })
      var node: [String: JSONValue] = ["name": "mat", "op": "aten.mm.default", "args": [["ref": "a"], ["ref": "b"]], "kwargs": [:],
                                       "out": ["dtype": "float32", "shape": shape]]
      if split > 1 { node["split"] = .number(Double(split)) }
      let meta = { (r: Int, c: Int) -> JSONValue in ["dtype": "float32", "shape": [.number(Double(r)), .number(Double(c))]] }
      let ir: JSONValue = ["inputs": [meta(M, K).merging(["name": "a"]), meta(K, N).merging(["name": "b"])], "nodes": [.object(node)]]
      let gen = try kernels.generateNodes(irJSON: Data(ir.jsonText.utf8), matmul: kernel)
      guard let parts = gen.nodes.first?.parts else { throw TestJobError(description: gen.nodes.first?.error ?? "mm made no kernel") }
      guard parts.count == 1, let part = parts.first else { throw TestJobError(description: "mm made \(parts.count) kernels") }
      let k = try Naga.translate(part.code, buffers: 3), w = part.workgroups + [1, 1]
      dispatches = [Dispatch(pipeline: try gpu.compile(k), buffers: [ab, bb, out], sizes: try gpu.sizes(k, [ab, bb, out]),
                             grid: MTLSize(width: w[0], height: w[1], depth: w[2]), group: k.workgroup, label: "mat",
                             op: "aten.mm.default", threadgroup: k.threadgroup)]
    }
    let ms = try gpu.time(dispatches, reps: warmUp(dispatches))
    let got = UnsafeBufferPointer(start: out.contents().bindMemory(to: Float.self, capacity: split * M * N), count: split * M * N)
    var worst = 0.0, top = 0.0
    for i in 0..<256 {
      let m = (i * 7919) % M, n = (i * 104729) % N
      var want = 0.0, sum = 0.0
      for k in 0..<K { want += Double(a[m * K + k]) * Double(b[k * N + n]) }
      for p in 0..<split { sum += Double(got[p * M * N + m * N + n]) }
      worst = max(worst, abs(sum - want))
      top = max(top, abs(want))
    }
    return ["M": .number(Double(M)), "K": .number(Double(K)), "N": .number(Double(N)), "kernel": .string(kernel),
            "split": .number(Double(split)), "ms": .number(ms), "tflops": .number(2 * Double(M * K * N) / ms / 1e9), "off": .number(worst / top)]
  }

  // MARK: msl

  /// Metal source compiled here, its function constants set, dispatched once on fresh buffers (checksums), then timed.
  private func msl(_ job: JSONValue) throws -> [String: JSONValue] {
    let device = gpu.device
    let library = try device.makeLibrary(source: job["source"]?.string ?? "", options: MTLCompileOptions())
    let constants = MTLFunctionConstantValues()
    for c in job["constants"]?.array ?? [] {
      guard let index = c["index"]?.int, let value = c["value"]?.double else { throw TestJobError(description: "a constant needs index and value") }
      switch c["type"]?.string ?? "uint" {
      case "uint": var v = UInt32(value); constants.setConstantValue(&v, type: .uint, index: index)
      case "float": var v = Float(value); constants.setConstantValue(&v, type: .float, index: index)
      case let t: throw TestJobError(description: "constant type \(t): uint or float")
      }
    }
    let function = try library.makeFunction(name: job["entry"]?.string ?? "", constantValues: constants)
    let pipeline = try device.makeComputePipelineState(function: function)
    var seed: UInt32 = 12345
    let specs = job["buffers"]?.array ?? []
    let buffers = try specs.map { spec -> MTLBuffer in
      let bytes = spec["bytes"]?.int ?? 0, words = bytes / 4
      var data = Data(count: bytes)
      switch spec["fill"]?.string ?? "zero" {
      case "zero": break
      case "index": data.replaceSubrange(0..<(words * 4), with: (0..<words).map { UInt32($0) }.withUnsafeBytes { Data($0) })
      case "random": data.replaceSubrange(0..<(words * 4), with: (0..<words).map { _ -> Float in
          seed = seed &* 1664525 &+ 1013904223
          return Float(Double(seed) / 4294967296 - 0.5)
        }.withUnsafeBytes { Data($0) })
      case let f: throw TestJobError(description: "buffer fill \(f): zero, random or index")
      }
      return try gpu.buffer(data.isEmpty ? Data(count: 4) : data)
    }
    let size = { (v: JSONValue?) -> MTLSize in let x = Self.ints(v) + [1, 1, 1]; return MTLSize(width: x[0], height: x[1], depth: x[2]) }
    let d = Dispatch(pipeline: pipeline, buffers: buffers, sizes: try gpu.buffer(bytes: 4), grid: size(job["grid"]), group: size(job["group"]),
                     label: "msl", op: job["entry"]?.string ?? "msl")
    try gpu.run([d])
    let checksums = zip(specs, buffers).map { spec, b -> JSONValue in
      .string(SHA256.hash(data: Data(bytes: b.contents(), count: spec["bytes"]?.int ?? 0)).map { String(format: "%02x", $0) }.joined())
    }
    _ = try warmUp([d])
    return ["ms": .number(try gpu.time([d], reps: max(1, job["reps"]?.int ?? 20))), "checksums": .array(checksums)]
  }
}

extension JSONValue {
  /// An object with `other`'s keys added (an object only).
  func merging(_ other: [String: JSONValue]) -> JSONValue {
    if case .object(let o) = self { .object(o.merging(other) { _, b in b }) } else { self }
  }
}
