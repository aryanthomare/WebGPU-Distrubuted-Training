import Foundation
import Metal

public enum MatmulInputs: String, Sendable { case bfloat16, float32 }

public struct RuntimeOptions: Sendable {
  public var matmul: String
  public var matmulInputs: MatmulInputs
  /// Where the matmul choice is remembered (matmul.json); nil: timed at every 'auto' load.
  public var cacheDir: URL?
  /// Bytes of buffers a graph may plan; nil: what this device allows (MTLDevice.recommendedMaxWorkingSetSize, and on
  /// iOS what the app may still allocate). Tests set it small.
  public var memoryBudget: Int?
  /// ios/shaders/matmul.metal (ShaderSource): what bfloat16 matmuls compile from.
  public var tensorShaders: String?
  public init(matmul: String = "auto", matmulInputs: MatmulInputs = .float32, cacheDir: URL? = nil, memoryBudget: Int? = nil,
              tensorShaders: String? = nil) {
    self.matmul = matmul
    self.matmulInputs = matmulInputs
    self.cacheDir = cacheDir
    self.memoryBudget = memoryBudget
    self.tensorShaders = tensorShaders
  }
}

/// The browser runtime's errors (device/runtime.js), by what the agent does with them.
public enum RuntimeError: Error, CustomStringConvertible {
  case outOfMemory(String), limitExceeded(String), gpu(String), unsupportedOps(String), nonFinite(String), invalid(String)
  public var description: String {
    switch self {
    case .outOfMemory(let m), .limitExceeded(let m), .gpu(let m), .unsupportedOps(let m), .nonFinite(let m), .invalid(let m): m
    }
  }
}

public struct ChunkResult: Sendable {
  public let steps: Int
  public let losses: [Float]
  public let gpuMs: Double
}

struct IRInput: Decodable {
  let name, dtype, role: String
  let shape: [Int]
  let state_dict, batch_name, hyper_name, state_name: String?
}
struct IROutput: Decodable { let ref, role: String; let replaces: String? }
struct IRHeader: Decodable { let batch_size: Int; let inputs: [IRInput]; let outputs: [IROutput] }

private let BYTES = 4 // every GPU storage element here (f32, i32, u32)
private let maxSteps = 65536 // data.js MAX_STEPS
private func numelOf(_ shape: [Int]) -> Int { shape.reduce(1, *) }

/// Steps per command buffer: fewer for big graphs, so one submit stays short (about 8,192 kernels at most).
func stepsPerSubmit(_ kernelsPerStep: Int) -> Int { min(64, max(1, 8192 / max(1, kernelsPerStep))) }

/// device/runtime.js in Swift: a whole training graph on the GPU, weights kept there between chunks. Its doc
/// comments are the contract; differences: weights are written straight into shared memory, float16 sets are decoded
/// and changes encoded on the CPU (same bits as host/transfer.py), and the step kernels are Metal from naga.
/// Used by one task at a time (the agent handles messages in order).
public final class Runtime: @unchecked Sendable {
  let gpu: GPU
  let header: IRHeader
  let prepared: PreparedGraph
  let options: RuntimeOptions
  let params, batchInputs, hyperInputs, consts, stateInputs: [IRInput]
  let paramOutputs, stateOutputs: [String]
  let lossRef: String
  var buffers: [String: MTLBuffer] = [:]
  var start: [String: MTLBuffer]? // float16 runs: the params as last set, what readChanges subtracts
  var weightsError: Error? // a failed setWeights: runChunk, readWeights and readChanges throw it until one succeeds
  var steps: [Dispatch] = []
  public private(set) var matmulChoice: MatmulChoice?
  public private(set) var plannedBytes = 0
  /// What the matmuls actually run with: bfloat16 asked for falls back to float32 when the tensor ops don't compile
  /// here (`tensorOpsError` says why); the agent's hello reports this value.
  public private(set) var matmulInputs: MatmulInputs = .float32
  public private(set) var tensorOpsError: String?
  /// How many matmul parts run on tensor ops.
  public private(set) var tensorMatmuls = 0
  /// The params' state_dict names in graph order (readWeights / readChanges keep this order for the wire).
  public var paramNames: [String] { params.map { $0.state_dict! } }

  /// The ops whose parts run on tensor ops with bfloat16 inputs, and where their two matrix operands start.
  static let tensorArgs = ["aten.mm.default": 0, "aten.addmm.default": 1, "aten.bmm.default": 0]

  public static func load(ir: Data, kernels: JSKernels, gpu: GPU, options: RuntimeOptions) async throws -> Runtime {
    let header: IRHeader
    do { header = try JSONDecoder().decode(IRHeader.self, from: ir) } catch { throw RuntimeError.invalid("graph: \(error)") }
    let prepared: PreparedGraph
    do { prepared = try kernels.prepare(irJSON: ir, matmul: options.matmul) } catch let e as JSError where e.message.hasPrefix("unsupported ops") {
      throw RuntimeError.unsupportedOps(e.message)
    }
    let rt = try Runtime(header, prepared, gpu, options)
    try rt.build(ir: ir, kernels: kernels)
    return rt
  }

  init(_ header: IRHeader, _ prepared: PreparedGraph, _ gpu: GPU, _ options: RuntimeOptions) throws {
    self.gpu = gpu
    self.header = header
    self.prepared = prepared
    self.options = options
    let role = { (r: String) in header.inputs.filter { $0.role == r } }
    params = role("param"); batchInputs = role("batch"); hyperInputs = role("hyper"); consts = role("const"); stateInputs = role("state")
    var outputOf: [String: String] = [:]
    for o in header.outputs where o.role == "param" || o.role == "state" { if let r = o.replaces { outputOf[r] = o.ref } }
    paramOutputs = params.map { outputOf[$0.name] ?? $0.name }
    stateOutputs = stateInputs.map { outputOf[$0.name] ?? $0.name }
    let stateNames = Set(stateInputs.map(\.name)), paramNames = Set(params.map(\.name))
    for (s, ref) in zip(stateInputs, stateOutputs) where ref != s.name && stateNames.contains(ref) {
      throw RuntimeError.invalid("state output for \(s.state_name ?? s.name) refers to another state input (\(ref)); not supported")
    }
    for (p, ref) in zip(params, paramOutputs) where ref != p.name && paramNames.contains(ref) {
      throw RuntimeError.invalid("param output for \(p.state_dict ?? p.name) refers to another param input (\(ref)); not supported")
    }
    guard let loss = header.outputs.first(where: { $0.role == "loss" })?.ref else { throw RuntimeError.invalid("graph has no loss output") }
    lossRef = loss
  }

  static func memoryBudget(_ device: MTLDevice) -> Int {
    var budget = Int(device.recommendedMaxWorkingSetSize)
    #if os(iOS)
    budget = min(budget, Int(os_proc_available_memory()))
    #endif
    return budget
  }

  private func build(ir: Data, kernels: JSKernels) throws {
    let device = gpu.device
    let limit = device.maxBufferLength
    for (name, meta) in prepared.metas.sorted(by: { $0.key < $1.key }) {
      let bytes = BYTES * numelOf(meta.shape)
      if bytes > limit { throw RuntimeError.limitExceeded("value \(name) is \(bytes) bytes, more than this GPU's limit (\(limit))") }
    }
    let bytesOf = { (name: String) in max(BYTES, numelOf(self.prepared.metas[name]!.shape) * BYTES) }
    let total = prepared.plan.slotBytes.reduce(0, +) + prepared.pinned.map(bytesOf).reduce(0, +)
    let budget = options.memoryBudget ?? Self.memoryBudget(device)
    if total > budget {
      throw RuntimeError.outOfMemory("GPU out-of-memory error: the graph needs \(total) bytes of buffers, more than this device's \(budget)")
    }
    let create = { (bytes: Int) throws -> MTLBuffer in
      do { let b = try self.gpu.buffer(bytes: bytes); self.plannedBytes += b.length; return b } catch { throw RuntimeError.outOfMemory("GPU out-of-memory error: \(error)") }
    }
    let slots = try prepared.plan.slotBytes.map(create)
    for name in prepared.pinned { buffers[name] = try create(bytesOf(name)) }
    for pair in prepared.plan.slotOf { buffers[pair.first] = slots[pair.second] }
    for pair in prepared.viewOf { buffers[pair.first] = buffers[pair.second] } // in order: chains resolve

    // bfloat16: every mm / addmm / bmm part (split-K partials too) on tensor ops, through two shared scratch buffers
    var tensor: TensorMatmul? = nil, scratch: (MTLBuffer, MTLBuffer)? = nil
    let nodeOf = Dictionary(prepared.nodes.compactMap { n in n["name"]?.string.map { ($0, n) } }, uniquingKeysWith: { a, _ in a })
    if options.matmulInputs == .bfloat16 {
      do {
        guard let source = options.tensorShaders else { throw GPUError(message: "no tensor-op shaders") }
        tensor = try TensorMatmul(gpu: gpu, source: source)
        matmulInputs = .bfloat16
      } catch { tensorOpsError = "\(error)" }
    }
    // 'auto': the matmul nodes also generated with reg8, as a second step list sharing every other step. Those on tensor
    // ops run neither kernel: timing them would say nothing, and the answer would be remembered for float32 loads too.
    let choosable = prepared.matmulNodes.filter { n in tensor == nil || Runtime.tensorArgs[nodeOf[n]?["op"]?.string ?? ""] == nil }
    let matmulNodes = Set(choosable)
    var alt: PreparedGraph? = nil
    if options.matmul == "auto" && !matmulNodes.isEmpty { alt = try? kernels.prepare(irJSON: ir, matmul: "reg8") }
    var key: String? = nil, remembered: String? = nil
    if let alt, let dir = options.cacheDir {
      let codes = choosable.flatMap { n in
        prepared.parts.filter { $0.node == n }.map(\.code) + alt.parts.filter { $0.node == n }.map(\.code)
      }
      key = MatmulCache.key(device: device, codes: codes)
      remembered = MatmulCache.get(dir, key!)
    }
    /// (B, M, K, N, S) of a matmul part, and its operands as (ref, transposed), bias first for addmm.
    let shapeOf = { (part: PreparedGraph.Part) throws -> (B: Int, M: Int, K: Int, N: Int, S: Int, args: [(String, Bool)]) in
      guard let node = nodeOf[part.node], let first = Runtime.tensorArgs[part.op] else { throw RuntimeError.invalid("node \(part.node): not a matmul") }
      let args = try (first..<(first + 2)).map { i -> (String, Bool) in
        guard let ref = node["args"]?[i]?["ref"]?.string else { throw RuntimeError.invalid("node \(part.node): operand \(i) is not a value") }
        return (ref, node["args"]?[i]?["t"]?.bool ?? false)
      }
      let S = node["split"]?.int ?? 1
      let out = self.prepared.metas[part.out]!.shape.dropFirst(S > 1 ? 1 : 0)
      let (B, M, N) = out.count == 3 ? (out[out.startIndex], out[out.startIndex + 1], out[out.startIndex + 2]) : (1, out.first!, out.last!)
      let a = self.prepared.metas[args[0].0]!.shape
      let K = args[0].1 ? a[a.count - 2] : a[a.count - 1]
      let bias = first == 1 ? [(node["args"]?[0]?["ref"]?.string ?? "", false)] : []
      return (B, M, K, N, S, bias + args)
    }
    if tensor != nil {
      let shapes = try prepared.parts.filter { Runtime.tensorArgs[$0.op] != nil && $0.numel > 0 }.map(shapeOf)
      do {
        scratch = (try gpu.buffer(bytes: shapes.map { $0.B * $0.M * $0.K * 2 }.max() ?? 4),
                   try gpu.buffer(bytes: shapes.map { $0.B * $0.K * $0.N * 2 }.max() ?? 4))
      } catch { throw RuntimeError.outOfMemory("GPU out-of-memory error: \(error)") }
      plannedBytes += scratch!.0.length + scratch!.1.length
      tensorMatmuls = shapes.count
    }
    var cache: [String: (MSLKernel, MTLComputePipelineState)] = [:]
    let compile = { (parts: [PreparedGraph.Part]) throws -> [Dispatch] in
      try parts.filter { $0.numel > 0 }.flatMap { part -> [Dispatch] in
        if let tensor, let scratch, Runtime.tensorArgs[part.op] != nil {
          let s = try shapeOf(part), buf = { (r: String) throws -> MTLBuffer in
            guard let b = self.buffers[r] else { throw RuntimeError.invalid("node \(part.node): no buffer for \(r)") }
            return b
          }
          let (a, b) = (s.args[s.args.count - 2], s.args[s.args.count - 1]), bias = s.args.count == 3 ? s.args[0].0 : nil
          return try tensor.dispatches(a: buf(a.0), ta: a.1, b: buf(b.0), tb: b.1, bias: bias.map(buf),
                                       biasShape: bias.map { self.prepared.metas[$0]!.shape } ?? [], out: buf(part.out),
                                       B: s.B, M: s.M, K: s.K, N: s.N, split: s.S, scratchA: scratch.0, scratchB: scratch.1,
                                       label: part.out, op: part.op)
        }
        let bound = try (part.refs + [part.out]).map { r in
          guard let b = self.buffers[r] else { throw RuntimeError.invalid("node \(part.node): no buffer for \(r)") }
          return b
        }
        let (kernel, pipeline): (MSLKernel, MTLComputePipelineState)
        if let c = cache[part.code] { (kernel, pipeline) = c } else {
          do {
            kernel = try Naga.translate(part.code, buffers: part.refs.count + 1)
            pipeline = try self.gpu.compile(kernel)
          } catch { throw RuntimeError.gpu("node \(part.node) (\(part.op)): \(error)") }
          cache[part.code] = (kernel, pipeline)
        }
        let w = part.workgroups + [1, 1]
        return [Dispatch(pipeline: pipeline, buffers: bound, sizes: try self.gpu.sizes(kernel, bound),
                        grid: MTLSize(width: w[0], height: w[1], depth: w[2]), group: kernel.workgroup, label: part.out, op: part.op,
                        threadgroup: kernel.threadgroup)]
      }
    }
    /// The parts with each matmul node's reg8 parts in place of its tiled ones.
    let withReg8 = { (alt: PreparedGraph) -> [PreparedGraph.Part] in
      let byNode = Dictionary(grouping: alt.parts, by: \.node)
      var done = Set<String>(), out: [PreparedGraph.Part] = []
      for p in self.prepared.parts {
        if !matmulNodes.contains(p.node) { out.append(p) } else if done.insert(p.node).inserted { out += byNode[p.node] ?? [] }
      }
      return out
    }
    if let remembered, let alt, let key, let dir = options.cacheDir {
      do { steps = try compile(remembered == "reg8" ? withReg8(alt) : prepared.parts) } catch {
        MatmulCache.set(dir, key, nil) // a remembered kernel that no longer builds: fail loudly, and time it next load
        throw error
      }
      matmulChoice = MatmulChoice(kernel: remembered, remembered: true)
      return
    }
    steps = try compile(prepared.parts)
    guard options.matmul == "auto" && !matmulNodes.isEmpty else { return }
    guard let alt, let reg8 = try? compile(withReg8(alt)) else { matmulChoice = MatmulChoice(kernel: "tiled"); return }
    let pairs = try timePairs(gpu: gpu, tiled: steps, reg8: reg8, maxReps: stepsPerSubmit(steps.count))
    let pairsJSON = "[" + pairs.map { "{\"tiled\":\($0.tiled),\"reg8\":\($0.reg8)}" }.joined(separator: ",") + "]"
    let kernel = try kernels.call("autotune.js", "pickMatmul", "[\(pairsJSON)]").trimmingCharacters(in: CharacterSet(charactersIn: "\""))
    let median = { (xs: [Double]) in Double(try kernels.call("autotune.js", "median", "[[\(xs.map { "\($0)" }.joined(separator: ","))]]")) }
    matmulChoice = MatmulChoice(kernel: kernel, tiledMs: try median(pairs.map(\.tiled)), reg8Ms: try median(pairs.map(\.reg8)))
    if kernel == "reg8" { steps = reg8 }
    if let key, let dir = options.cacheDir { MatmulCache.set(dir, key, kernel) }
  }

  private func write(_ buffer: MTLBuffer, _ data: Data) {
    data.withUnsafeBytes { if let p = $0.baseAddress { buffer.contents().copyMemory(from: p, byteCount: min(data.count, buffer.length)) } }
  }

  private func read(_ buffer: MTLBuffer, _ bytes: Int) -> Data { Data(bytes: buffer.contents(), count: bytes) }

  /// runtime.js setWeights: the params plus the graph's constants, checked against the graph; optimizer state reset
  /// to zeros; float16 tensors (a float16 run's download) decoded, and from then on the params kept as `start` too.
  public func setWeights(_ weights: [String: Tensor]) async throws {
    let loaded = params + consts, expected = loaded.map { $0.state_dict! }
    let missing = expected.filter { weights[$0] == nil }
    if !missing.isEmpty { throw RuntimeError.invalid("weights: missing \(missing.joined(separator: ", "))") }
    let extra = weights.keys.filter { !expected.contains($0) }.sorted()
    if !extra.isEmpty { throw RuntimeError.invalid("weights: unexpected \(extra.joined(separator: ", "))") }
    for p in loaded {
      let t = weights[p.state_dict!]!
      if t.dtype != p.dtype { throw RuntimeError.invalid("weight \(p.state_dict!): dtype \(t.dtype) does not match the graph (\(p.dtype))") }
      if t.shape != p.shape { throw RuntimeError.invalid("weight \(p.state_dict!): shape \(t.shape) does not match the graph \(p.shape)") }
      if t.wire == "float16" && t.scaleExp != 0 {
        throw RuntimeError.invalid("weight \(p.state_dict!): float16 weights carry no scale (scale_exp \(t.scaleExp))")
      }
    }
    for s in stateInputs { memset(buffers[s.name]!.contents(), 0, buffers[s.name]!.length) }
    var half = false
    for p in loaded {
      let t = weights[p.state_dict!]!
      if t.wire == "float16" { half = true; write(buffers[p.name]!, t.float32Values().withUnsafeBytes { Data($0) }) } else { write(buffers[p.name]!, t.data) }
    }
    if half && start == nil {
      do {
        start = try Dictionary(uniqueKeysWithValues: params.map { ($0.name, try gpu.buffer(bytes: numelOf($0.shape) * BYTES)) })
        plannedBytes += start!.values.map(\.length).reduce(0, +)
      } catch {
        start = nil
        weightsError = RuntimeError.outOfMemory("GPU out-of-memory error (setting weights): \(error)")
        throw weightsError!
      }
    }
    if let start { for p in params { start[p.name]!.contents().copyMemory(from: buffers[p.name]!.contents(), byteCount: numelOf(p.shape) * BYTES) } }
    weightsError = nil
  }

  private func checkWeights() throws { if let weightsError { throw weightsError } }

  private func commandBuffer() throws -> MTLCommandBuffer {
    guard let cb = gpu.queue.makeCommandBuffer() else { throw RuntimeError.gpu("GPU error: no command buffer") }
    return cb
  }

  private static func failure(_ cb: MTLCommandBuffer) -> RuntimeError? {
    guard let e = cb.error else { return nil }
    if (e as NSError).domain == MTLCommandBufferErrorDomain && (e as NSError).code == MTLCommandBufferError.outOfMemory.rawValue {
      return .outOfMemory("GPU out-of-memory error: \(e.localizedDescription)")
    }
    return .gpu("GPU error: \(e.localizedDescription)")
  }

  /// runtime.js runChunk: one step per batch_size rows (data.js's checks first), each continuing from the last one's
  /// weights; steps submitted stepsPerSubmit at a time, losses read once at the end.
  public func runChunk(_ chunk: [String: Tensor], hyper: [String: Double]) async throws -> ChunkResult {
    try checkWeights()
    let b = header.batch_size
    let missing = batchInputs.map { $0.batch_name! }.filter { chunk[$0] == nil }
    if !missing.isEmpty { throw RuntimeError.invalid("chunk: missing \(missing.joined(separator: ", "))") }
    var rowsN: Int? = nil
    for i in batchInputs {
      let t = chunk[i.batch_name!]!
      if t.dtype != i.dtype { throw RuntimeError.invalid("chunk \(i.batch_name!): dtype \(t.dtype) does not match the graph (\(i.dtype))") }
      if Array(t.shape.dropFirst()) != Array(i.shape.dropFirst()) {
        throw RuntimeError.invalid("chunk \(i.batch_name!): row shape \(Array(t.shape.dropFirst())) does not match the graph \(Array(i.shape.dropFirst()))")
      }
      if let r = rowsN, t.shape.first != r { throw RuntimeError.invalid("chunk: batch tensors have different row counts (\(r) vs \(t.shape.first ?? 0))") }
      rowsN = t.shape.first
    }
    guard let rows = rowsN, rows > 0 else { throw RuntimeError.invalid("chunk has no rows") }
    if rows % b != 0 { throw RuntimeError.invalid("chunk has \(rows) rows, not a multiple of \(b) (the batch size)") }
    let stepCount = rows / b
    if stepCount > maxSteps { throw RuntimeError.invalid("chunk has \(stepCount) steps: too many steps (max \(maxSteps))") }
    for i in batchInputs where chunk[i.batch_name!]!.data.count > gpu.device.maxBufferLength {
      throw RuntimeError.limitExceeded("chunk \(i.batch_name!) is \(chunk[i.batch_name!]!.data.count) bytes, more than this GPU's maxBufferSize (\(gpu.device.maxBufferLength))")
    }
    for h in hyperInputs {
      guard let v = hyper[h.hyper_name!] else { throw RuntimeError.invalid("hyper: missing \(h.hyper_name!)") }
      let data = h.dtype == "float32" ? withUnsafeBytes(of: Float(v)) { Data($0) } : withUnsafeBytes(of: Int32(v)) { Data($0) }
      write(buffers[h.name]!, data)
    }
    let uploaded: [String: MTLBuffer]
    do { uploaded = try Dictionary(uniqueKeysWithValues: batchInputs.map { ($0.batch_name!, try gpu.buffer(chunk[$0.batch_name!]!.data)) }) } catch {
      throw RuntimeError.outOfMemory("GPU out-of-memory error: \(error)")
    }
    let losses = try gpu.buffer(bytes: stepCount * BYTES)
    let group = stepsPerSubmit(steps.count)
    let t0 = Date()
    var submitted: [MTLCommandBuffer] = []
    for first in stride(from: 0, to: stepCount, by: group) {
      let cb = try commandBuffer()
      for i in first..<min(first + group, stepCount) {
        if let blit = cb.makeBlitCommandEncoder() {
          for inp in batchInputs {
            let size = numelOf(Array(inp.shape.dropFirst())) * BYTES * b
            blit.copy(from: uploaded[inp.batch_name!]!, sourceOffset: i * size, to: buffers[inp.name]!, destinationOffset: 0, size: size)
          }
          blit.endEncoding()
        }
        guard let enc = cb.makeComputeCommandEncoder() else { throw RuntimeError.gpu("GPU error: no compute encoder") }
        for d in steps {
          enc.setComputePipelineState(d.pipeline)
          for (k, buf) in d.buffers.enumerated() { enc.setBuffer(buf, offset: 0, index: k) }
          enc.setBuffer(d.sizes, offset: 0, index: d.buffers.count)
          for (k, bytes) in d.threadgroup.enumerated() { enc.setThreadgroupMemoryLength(bytes, index: k) }
          enc.dispatchThreadgroups(d.grid, threadsPerThreadgroup: d.group)
        }
        enc.endEncoding()
        guard let blit = cb.makeBlitCommandEncoder() else { throw RuntimeError.gpu("GPU error: no blit encoder") }
        blit.copy(from: buffers[lossRef]!, sourceOffset: 0, to: losses, destinationOffset: i * BYTES, size: BYTES)
        for (p, out) in zip(params, paramOutputs) where out != p.name && numelOf(p.shape) > 0 {
          blit.copy(from: buffers[out]!, sourceOffset: 0, to: buffers[p.name]!, destinationOffset: 0, size: numelOf(p.shape) * BYTES)
        }
        for (s, out) in zip(stateInputs, stateOutputs) where out != s.name && numelOf(s.shape) > 0 {
          blit.copy(from: buffers[out]!, sourceOffset: 0, to: buffers[s.name]!, destinationOffset: 0, size: numelOf(s.shape) * BYTES)
        }
        blit.endEncoding()
      }
      cb.commit()
      submitted.append(cb)
    }
    for cb in submitted { await cb.completed(); if let e = Self.failure(cb) { throw e } }
    let gpuMs = Date().timeIntervalSince(t0) * 1000 // first submit -> results back: the device-side GPU time M11 logs
    let values = Array(UnsafeBufferPointer(start: losses.contents().bindMemory(to: Float.self, capacity: stepCount), count: stepCount))
    return ChunkResult(steps: stepCount, losses: values, gpuMs: gpuMs)
  }

  private func named(_ names: [String]?) -> [IRInput] {
    guard let names else { return params }
    let want = Set(names)
    return params.filter { want.contains($0.state_dict!) }
  }

  /// The current weights (`names`: only those params), as float32 tensors keyed by state_dict name.
  public func readWeights(_ names: [String]?) async throws -> [String: Tensor] {
    try checkWeights()
    return Dictionary(uniqueKeysWithValues: named(names).map { p in
      (p.state_dict!, Tensor(dtype: p.dtype, shape: p.shape, data: read(buffers[p.name]!, numelOf(p.shape) * BYTES)))
    })
  }

  /// runtime.js readChanges: trained - start per param as float16 planes with its scale (TensorSet.float16Change).
  public func readChanges(_ names: [String]?) async throws -> [String: Tensor] {
    try checkWeights()
    guard let start else { throw RuntimeError.invalid("readChanges: no start weights (set float16 weights first)") }
    var out: [String: Tensor] = [:]
    for p in named(names) {
      let n = numelOf(p.shape)
      let trained = buffers[p.name]!.contents().bindMemory(to: Float.self, capacity: max(1, n))
      let from = start[p.name]!.contents().bindMemory(to: Float.self, capacity: max(1, n))
      let change = (0..<n).map { trained[$0] - from[$0] }
      guard let t = TensorSet.float16Change(change, shape: p.shape) else { throw RuntimeError.nonFinite("non-finite change in \(p.state_dict!)") }
      out[p.state_dict!] = t
    }
    return out
  }

  /// runtime.js merge: each named param := alpha * own + (1 - alpha) * merged (one float32 rounding); with start
  /// buffers the merged values become the start. Optimizer state is not touched; everything is checked first.
  public func merge(_ tensors: [String: Tensor], alpha: Double) async throws {
    try checkWeights()
    let byName = Dictionary(uniqueKeysWithValues: params.map { ($0.state_dict!, $0) })
    for (k, t) in tensors.sorted(by: { $0.key < $1.key }) {
      guard let p = byName[k] else { throw RuntimeError.invalid("merge: \(k) is not a param of the graph") }
      if t.shape != p.shape { throw RuntimeError.invalid("merge: \(k) has shape \(t.shape), the graph \(p.shape)") }
    }
    for (k, t) in tensors {
      let p = byName[k]!, n = numelOf(p.shape), g = t.float32Values()
      let own = buffers[p.name]!.contents().bindMemory(to: Float.self, capacity: max(1, n))
      for i in 0..<n { own[i] = Float(alpha * Double(own[i]) + (1 - alpha) * Double(g[i])) }
      if let start { write(start[p.name]!, g.withUnsafeBytes { Data($0) }) }
    }
  }

  public func destroy() {
    buffers.removeAll()
    start = nil
    steps.removeAll()
  }
}
