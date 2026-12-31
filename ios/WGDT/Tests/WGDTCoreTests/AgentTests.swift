// device/tests/agent.test.js, ported: the agent's protocol logic against fake I/O and a fake runtime.
import Foundation
import Metal
import Testing
@testable import WGDTCore

final class Box<T>: @unchecked Sendable {
  private let lock = NSLock()
  private var value: T
  init(_ v: T) { value = v }
  func with<R>(_ f: (inout T) -> R) -> R { lock.lock(); defer { lock.unlock() }; return f(&value) }
  var get: T { with { $0 } }
}

struct TestError: Error, CustomStringConvertible { let description: String; init(_ m: String) { description = m } }

let spiral = repo.appendingPathComponent("fixtures/ir/spiral_mlp")
func fx(_ name: String) -> Data { try! Data(contentsOf: spiral.appendingPathComponent(name)) }
let chunkRows = try! TensorSet.decode(fx("chunk.wgts"))["x"]!.shape[0]

/// Rows [a, b) of an encoded tensor set, re-encoded (a chunk part).
func partOf(_ bytes: Data, _ a: Int, _ b: Int) -> Data {
  TensorSet.encode(try! TensorSet.decodeOrdered(bytes).map { name, t in
    let per = t.shape.dropFirst().reduce(1, *) * 4
    return (name, Tensor(dtype: t.dtype, shape: [b - a] + t.shape.dropFirst(), data: t.data.subdata(in: (a * per)..<(b * per))))
  })
}

final class FakeRuntime: AgentRuntime, @unchecked Sendable {
  let options: Options, log: Box<[String]>, reads = Box(["weights": 0, "changes": 0]), named = Box(["weights": [[String]?](), "changes": []])
  let weights = try! TensorSet.decode(fx("after_chunk.wgts"))
  let changes = try! TensorSet.decode(try! Data(contentsOf: transfer.appendingPathComponent("spiral_change.wgts")))
  let setLeft: Box<[Error]>, runs = Box(0)
  struct Options { var runError: String?; var matmulChoice: MatmulChoice?; var changeError: String?; var setErrors: [Error] = []
                   var onRun: (@Sendable (Int) async -> Void)? }
  init(_ o: Options, log: Box<[String]>) { options = o; self.log = log; setLeft = Box(o.setErrors) }
  var matmulChoice: MatmulChoice? { options.matmulChoice }
  var paramNames: [String] { ["0.weight", "0.bias", "2.weight", "2.bias"] }
  func setWeights(_ w: [String: Tensor]) async throws {
    log.with { $0.append("set") }
    try await Task.sleep(for: .milliseconds(1)) // the GPU answers later
    if let e = setLeft.with({ $0.isEmpty ? nil : $0.removeFirst() }) { throw e }
  }
  func runChunk(_ chunk: [String: Tensor], hyper: [String: Double]) async throws -> ChunkResult {
    if let e = options.runError { throw TestError(e) }
    let n = chunk["x"]!.shape[0], steps = n / 8
    log.with { $0.append("run-start \(n)") }
    let k = runs.with { $0 += 1; return $0 }
    await options.onRun?(k) // the test can deliver a message while this part trains
    try await Task.sleep(for: .milliseconds(5))
    log.with { $0.append("run-end \(n)") }
    return ChunkResult(steps: steps, losses: (0..<steps).map { 1 - Float($0) / 100 }, gpuMs: 2)
  }
  func readWeights(_ names: [String]?) async throws -> [String: Tensor] {
    reads.with { $0["weights"]! += 1 }; named.with { $0["weights"]!.append(names) }; return only(weights, names)
  }
  func readChanges(_ names: [String]?) async throws -> [String: Tensor] {
    reads.with { $0["changes"]! += 1 }; named.with { $0["changes"]!.append(names) }
    if let e = options.changeError { throw RuntimeError.nonFinite(e) }
    return only(changes, names)
  }
  private func only(_ t: [String: Tensor], _ names: [String]?) -> [String: Tensor] { names.map { n in t.filter { n.contains($0.key) } } ?? t }
  func merge(_ t: [String: Tensor], alpha: Double) async throws { log.with { $0.append("merge \(alpha)") } }
  func destroy() {}
}

struct Setup {
  var agent: Agent!
  var ids: [String: String] = [:], parts: [String] = []
  let sent = Box([JSONValue]()), fetched = Box([String]()), uploads = Box([Data]()), uploadTypes = Box([String?]()), log = Box([String]())
  let loads = Box(0)
  var runtime: FakeRuntime!
  var types: [String] { sent.get.map { $0["type"]?.string ?? "" } }
}

struct Opts {
  var corrupt = 0, loadError: String? = nil, runError: String? = nil, uploadError: String? = nil, badPart = false
  var cacheBytes = 0, rangeErrors = 0, matmulChoice: MatmulChoice? = nil, changeError: String? = nil
  var setErrors: [Error] = [], uploadFails = 0
  var onRun: (@Sendable (Int) async -> Void)? = nil
}

func setup(_ o: Opts = Opts(), onRun: (@Sendable (Agent, [String: String], [String]) -> (@Sendable (Int) async -> Void))? = nil) -> Setup {
  var s = Setup()
  var objs: [String: Data] = [:]
  let add = { (b: Data) -> String in let id = TensorSet.contentId(b); objs[id] = b; return id }
  s.ids = ["graph": add(fx("graph.json")), "weights": add(fx("weights.wgts")), "probe": add(fx("probe.wgts")), "chunk": add(fx("chunk.wgts"))]
  s.parts = [add(partOf(fx("chunk.wgts"), 0, 16)), add(partOf(fx("chunk.wgts"), 16, chunkRows))]
  s.ids["merge"] = add(partOf(fx("chunk.wgts"), 0, 8)) // any tensor set: the fake runtime only logs the merge
  s.ids["badMerge"] = String(repeating: "f", count: 64) // not served
  let served = objs, ids = s.ids, parts = s.parts
  let corrupt = Box(o.corrupt), range = Box(o.rangeErrors), uploadFails = Box(o.uploadFails)
  let agentBox = Box<Agent?>(nil)
  var ro = FakeRuntime.Options(runError: o.runError, matmulChoice: o.matmulChoice, changeError: o.changeError, setErrors: o.setErrors)
  if let onRun { ro.onRun = { n in await onRun(agentBox.get!, ids, parts)(n) } }
  let runtime = FakeRuntime(ro, log: s.log)
  s.runtime = runtime
  let (sent, fetched, uploads, types, log, loads) = (s.sent, s.fetched, s.uploads, s.uploadTypes, s.log, s.loads)
  s.agent = Agent(
    send: { m in sent.with { $0.append(m) }; log.with { $0.append("send \(m["type"]?.string ?? "")") } },
    getObject: { id in
      fetched.with { $0.append(id) }
      log.with { $0.append("fetch \(id)") }
      if id == ids["weights"] && range.with({ $0 -= 1; return $0 >= 0 }) { throw RuntimeError.outOfMemory("Array buffer allocation failed") }
      if o.badPart && id == parts[1] { return Data([1, 2, 3]) }
      guard var bytes = served[id] else { throw TestError("GET /obj/\(id): 404") }
      if corrupt.with({ $0 -= 1; return $0 >= 0 }) { bytes[bytes.count - 1] ^= 1 }
      return bytes
    },
    upload: { round, bytes, type in
      if let e = o.uploadError { throw TestError(e) }
      if uploadFails.with({ $0 -= 1; return $0 >= 0 }) { throw TestError("upload for round \(round): 409 not the current round") }
      uploads.with { $0.append(bytes) }
      types.with { $0.append(type) }
      return "w\(round)"
    },
    loadRuntime: { _ in loads.with { $0 += 1 }; if let e = o.loadError { throw TestError(e) }; return runtime },
    cacheBytes: o.cacheBytes)
  agentBox.with { $0 = s.agent }
  return s
}

func probe(_ s: Setup, _ round: Int) -> JSONValue {
  ["type": "probe", "round": .number(Double(round)), "graph_id": .string(s.ids["graph"]!), "weights_id": .string(s.ids["weights"]!),
   "batch_id": .string(s.ids["probe"]!), "hyper": ["lr": 0.1]]
}
func job(_ s: Setup, _ round: Int, _ chunks: [String]? = nil, _ extra: [String: JSONValue] = [:]) -> JSONValue {
  var m: [String: JSONValue] = ["type": "job", "round": .number(Double(round)), "chunk_ids": .array((chunks ?? [s.ids["chunk"]!]).map { .string($0) }),
                                "steps": .number(Double(chunkRows / 8)), "hyper": ["lr": 0.1]]
  m.merge(extra) { _, b in b }
  return .object(m)
}
func sjob(_ s: Setup, _ round: Int, _ chunks: [String]? = nil, _ extra: [String: JSONValue] = [:]) -> JSONValue {
  job(s, round, chunks, ["stream": true, "group": ["0.weight"]].merging(extra) { _, b in b })
}
func mergeMsg(_ ids: [String: String], _ round: Int, _ alpha: Double, _ id: String? = nil) -> JSONValue {
  ["type": "merge", "round": .number(Double(round)), "weights_id": .string(id ?? ids["merge"]!), "alpha": .number(alpha)]
}
func tick() async throws { try await Task.sleep(for: .milliseconds(20)) }

@Test func probeThenJobSendsProbeResultAndResult() async throws {
  let s = setup()
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(job(s, 1))
  #expect(s.types == ["probe_result", "result"])
  #expect(s.sent.get[0] == ["type": "probe_result", "round": 1, "gpu_ms": 2, "loss": 1])
  let r = s.sent.get[1]
  #expect(r["round"] == 1 && r["samples"]?.int == 8 + chunkRows && r["weights_id"] == "w1")
  if case .array(let l) = r["losses"]! { #expect(l.count == chunkRows / 8) }
  #expect(s.uploads.get[0] == TensorSet.encode(try TensorSet.decodeOrdered(fx("after_chunk.wgts"))))
}

@Test func changeJobUploadsTheChangeSet() async throws {
  let s = setup()
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(job(s, 1, nil, ["result_kind": "change"]))
  #expect(s.runtime.reads.get == ["weights": 0, "changes": 1])
  #expect(s.uploads.get[0] == (try Data(contentsOf: transfer.appendingPathComponent("spiral_change.wgts")))) // the host's bytes
  #expect(s.types == ["probe_result", "result"] && s.sent.get[1]["weights_id"] == "w1")
  let plain = setup()
  await plain.agent.handle(probe(plain, 1))
  await plain.agent.handle(job(plain, 1))
  #expect(plain.runtime.reads.get == ["weights": 1, "changes": 0])
}

@Test func gzipUploadEncoding() async throws {
  let s = setup()
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(job(s, 1, nil, ["result_kind": "change", "upload_encoding": "gzip"]))
  let change = try Data(contentsOf: transfer.appendingPathComponent("spiral_change.wgts"))
  #expect(s.uploadTypes.get == ["application/gzip"])
  #expect(s.uploads.get[0] == (try TensorSet.gzip(change)) && s.uploads.get[0].count < change.count)
  #expect(s.types.last == "result")
}

@Test func unknownOrNoUploadEncodingUploadsAsIs() async throws {
  for extra: [String: JSONValue] in [["upload_encoding": "zstd"], [:]] {
    let s = setup()
    await s.agent.handle(probe(s, 1))
    await s.agent.handle(job(s, 1, nil, extra.merging(["result_kind": "change"]) { a, _ in a }))
    #expect(s.uploads.get[0] == (try Data(contentsOf: transfer.appendingPathComponent("spiral_change.wgts"))))
    #expect(s.uploadTypes.get == [nil])
  }
}

@Test func nonFiniteChangeIsReported() async throws {
  let s = setup(Opts(changeError: "non-finite change in 0.weight"))
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(job(s, 1, nil, ["result_kind": "change"]))
  #expect(s.uploads.get.isEmpty)
  #expect(s.sent.get.last == ["type": "error", "code": "non_finite", "round": 1, "message": "non-finite change in 0.weight"])
  await s.agent.handle(probe(s, 2))
  #expect(s.loads.get == 1 && s.types.last == "probe_result")
}

@Test func probeResultCarriesTheMatmulChoice() async throws {
  let s = setup(Opts(matmulChoice: MatmulChoice(kernel: "reg8", tiledMs: 44, reg8Ms: 34)))
  await s.agent.handle(probe(s, 1))
  #expect(s.sent.get[0]["matmul"] == ["kernel": "reg8", "tiled_ms": 44, "reg8_ms": 34, "remembered": false])
  let r = setup(Opts(matmulChoice: MatmulChoice(kernel: "tiled", remembered: true)))
  await r.agent.handle(probe(r, 1))
  #expect(r.sent.get[0]["matmul"] == ["kernel": "tiled", "tiled_ms": .null, "reg8_ms": .null, "remembered": true])
}

@Test func graphIsFetchedAndLoadedOnce() async throws {
  let s = setup()
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(probe(s, 2))
  #expect(s.fetched.get.filter { $0 == s.ids["graph"] }.count == 1 && s.loads.get == 1)
  #expect(s.types == ["probe_result", "probe_result"])
}

@Test func hashMismatchIsRetriedOnceThenReported() async throws {
  let twice = setup(Opts(corrupt: 2))
  await twice.agent.handle(probe(twice, 1))
  #expect(twice.sent.get.map { [$0["type"], $0["code"], $0["round"]] } == [["error", "hash_mismatch", 1]])
  let once = setup(Opts(corrupt: 1))
  await once.agent.handle(probe(once, 1))
  #expect(once.types == ["probe_result"])
}

@Test func unsupportedOpsAndGpuErrorsAreMapped() async throws { // Review Focus 3
  let ops = setup(Opts(loadError: "unsupported ops: aten.foo.default, aten.bar.default"))
  await ops.agent.handle(probe(ops, 1))
  #expect(ops.sent.get[0]["code"] == "unsupported_ops" && ops.sent.get[0]["detail"]?["ops"] == ["aten.foo.default", "aten.bar.default"])
  let lost = setup(Opts(runError: "GPU error: device lost"))
  await lost.agent.handle(probe(lost, 1))
  #expect(lost.sent.get[0]["code"] == "gpu_error" && lost.sent.get[0]["round"] == 1)
  await lost.agent.handle(probe(lost, 2))
  #expect(lost.loads.get == 2) // rebuilt after a GPU error
  let big = setup(Opts(runError: "chunk has 70000 steps: too many steps (max 65536)"))
  await big.agent.handle(probe(big, 1))
  #expect(big.sent.get[0]["code"] == "limit_exceeded")
}

@Test func runtimeUnsupportedOpsErrorReachesTheHost() async throws { // Review Focus 3, the real runtime's error
  var ir = try JSONSerialization.jsonObject(with: fx("graph.json")) as! [String: Any]
  ir["ops"] = (ir["ops"] as! [String]) + ["aten.fake.default"]
  let graph = try JSONSerialization.data(withJSONObject: ir), id = TensorSet.contentId(graph)
  let sent = Box([JSONValue]())
  let kernels = try JSKernels(source: .directory(deviceDir)), gpu = try GPU()
  let agent = Agent(send: { m in sent.with { $0.append(m) } }, getObject: { _ in graph }, upload: { _, _, _ in "" },
                    loadRuntime: { ir in try await Runtime.load(ir: ir, kernels: kernels, gpu: gpu, options: RuntimeOptions(matmul: "tiled")) })
  await agent.handle(["type": "probe", "round": 1, "graph_id": .string(id), "weights_id": "x", "batch_id": "y", "hyper": ["lr": 0.1]])
  #expect(sent.get.first?["code"] == "unsupported_ops" && sent.get.first?["detail"]?["ops"] == ["aten.fake.default"])
}

@Test func backgroundedJobIsGpuError() async throws { // Review Focus 4: Metal refuses work from the background
  let s = setup(Opts(runError: "GPU error: Insufficient Permission (to submit GPU work from background) (00000006:kIOGPUCommandBufferCallbackErrorBackgroundExecutionNotPermitted)"))
  await s.agent.handle(probe(s, 1))
  #expect(s.sent.get.first?["code"] == "gpu_error")
  await s.agent.handle(probe(s, 2))
  #expect(s.loads.get == 2)
}

@Test func staleJobIsIgnored() async throws {
  let s = setup()
  await s.agent.handle(probe(s, 2))
  await s.agent.handle(job(s, 1))
  #expect(s.types == ["probe_result"])
}

@Test func rejectedUploadKeepsTheRuntime() async throws {
  let s = setup(Opts(uploadError: "upload for round 1: 409 not the current round"))
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(job(s, 1))
  await s.agent.handle(probe(s, 2))
  #expect(s.types == ["probe_result", "probe_result"] && s.loads.get == 1)
}

@Test func jobPrefetchesTheNextPart() async throws {
  let s = setup()
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(job(s, 1, s.parts))
  let log = s.log.get
  #expect(log.firstIndex(of: "fetch \(s.parts[1])")! < log.firstIndex(of: "run-end 16")!)
  let r = s.sent.get.last!
  #expect(r["type"] == "result" && r["gpu_ms"] == 4 && r["samples"]?.int == 8 + chunkRows)
}

@Test func failingPartFetchReportsOneError() async throws {
  let s = setup(Opts(badPart: true))
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(job(s, 1, s.parts))
  try await tick()
  #expect(s.sent.get.map { [$0["type"], $0["code"]] } == [["probe_result", nil], ["error", "hash_mismatch"]])
}

@Test func sameWeightsIdIsNotFetchedAgain() async throws {
  let s = setup(Opts(cacheBytes: 1_000_000_000))
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(probe(s, 2))
  #expect(s.fetched.get.filter { $0 == s.ids["weights"] }.count == 1 && s.types == ["probe_result", "probe_result"])
}

@Test func weightsLargerThanTheCacheAreFetchedEveryTime() async throws {
  let s = setup(Opts(cacheBytes: 100))
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(probe(s, 2))
  #expect(s.fetched.get.filter { $0 == s.ids["weights"] }.count == 2)
}

@Test func welcomeEmptiesTheCache() async throws {
  let s = setup(Opts(cacheBytes: 1_000_000_000))
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(["type": "welcome", "accepted": true])
  await s.agent.handle(probe(s, 2))
  #expect(s.fetched.get.filter { $0 == s.ids["weights"] }.count == 2)
}

@Test func outOfMemoryOnProbeDropsTheCacheAndRetriesOnce() async throws {
  let s = setup(Opts(cacheBytes: 1_000_000_000, rangeErrors: 1))
  await s.agent.handle(probe(s, 1))
  #expect(s.types == ["probe_result"] && s.fetched.get.filter { $0 == s.ids["weights"] }.count == 2)
  let twice = setup(Opts(rangeErrors: 2))
  await twice.agent.handle(probe(twice, 1))
  #expect(twice.sent.get.map { [$0["type"], $0["code"], $0["round"]] } == [["error", "limit_exceeded", 1]])
}

@Test func outOfMemorySettingTheWeightsRetriesTheProbe() async throws {
  let oom = { RuntimeError.outOfMemory("GPU out-of-memory error (setting weights): injected") }
  let s = setup(Opts(cacheBytes: 1_000_000_000, setErrors: [oom()]))
  await s.agent.handle(probe(s, 1))
  #expect(s.types == ["probe_result"] && s.fetched.get.filter { $0 == s.ids["weights"] }.count == 2)
  let log = s.log.get
  #expect(log.filter { $0 == "set" }.count == 2 && log.firstIndex(of: "run-start 8")! > log.lastIndex(of: "set")!)
  let twice = setup(Opts(setErrors: [oom(), oom()]))
  await twice.agent.handle(probe(twice, 1))
  #expect(twice.sent.get.map { [$0["type"], $0["code"], $0["round"]] } == [["error", "limit_exceeded", 1]])
  #expect(!twice.log.get.contains { $0.hasPrefix("run-start") })
}

@Test func gpuErrorSettingTheWeightsRebuildsTheRuntime() async throws {
  let s = setup(Opts(setErrors: [RuntimeError.gpu("GPU error: injected")]))
  await s.agent.handle(probe(s, 1))
  #expect(s.sent.get.map { [$0["type"], $0["code"], $0["round"]] } == [["error", "gpu_error", 1]])
  #expect(!s.log.get.contains { $0.hasPrefix("run-start") })
  await s.agent.handle(probe(s, 2))
  #expect(s.types.last == "probe_result" && s.loads.get == 2)
}

@Test func prefetchedBatchAndFirstPartAreUsed() async throws {
  let s = setup()
  await s.agent.prefetch(["type": "prefetch", "round": 1, "batch_id": .string(s.ids["probe"]!), "chunk_ids": .array(s.parts.map { .string($0) })])
  try await tick()
  #expect(Set(s.fetched.get) == [s.ids["probe"]!, s.parts[0]])
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(job(s, 1, s.parts))
  #expect(s.types == ["probe_result", "result"])
  for id in [s.ids["probe"]!] + s.parts { #expect(s.fetched.get.filter { $0 == id }.count == 1) }
}

@Test func secondPrefetchReplacesTheFirstButNotTheRunningJobs() async throws {
  let a = setup()
  await a.agent.prefetch(["type": "prefetch", "round": 1, "batch_id": .string(a.ids["probe"]!), "chunk_ids": .array(a.parts.map { .string($0) })])
  await a.agent.prefetch(["type": "prefetch", "round": 2, "batch_id": .string(a.ids["chunk"]!), "chunk_ids": [.string(a.parts[1])]])
  try await tick()
  await a.agent.handle(probe(a, 1))
  #expect(a.fetched.get.filter { $0 == a.ids["probe"] }.count == 2)
  let b = setup()
  await b.agent.prefetch(["type": "prefetch", "round": 1, "batch_id": .string(b.ids["probe"]!), "chunk_ids": .array(b.parts.map { .string($0) })])
  await b.agent.handle(probe(b, 1))
  await b.agent.prefetch(["type": "prefetch", "round": 2, "batch_id": .string(b.ids["chunk"]!), "chunk_ids": [.string(b.parts[1])]])
  await b.agent.handle(job(b, 1, [b.parts[0]]))
  #expect(b.fetched.get.filter { $0 == b.parts[0] }.count == 1)
}

@Test func failedPrefetchFallsBackToAFreshFetch() async throws {
  let s = setup(Opts(corrupt: 4))
  await s.agent.prefetch(["type": "prefetch", "round": 1, "batch_id": .string(s.ids["probe"]!), "chunk_ids": .array(s.parts.map { .string($0) })])
  try await tick()
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(job(s, 1, s.parts))
  #expect(s.types == ["probe_result", "result"])
}

@Test func welcomeDropsHeldPrefetches() async throws {
  let s = setup()
  await s.agent.prefetch(["type": "prefetch", "round": 1, "batch_id": .string(s.ids["probe"]!), "chunk_ids": .array(s.parts.map { .string($0) })])
  try await tick()
  await s.agent.handle(["type": "welcome", "accepted": true])
  await s.agent.handle(probe(s, 1))
  #expect(s.fetched.get.filter { $0 == s.ids["probe"] }.count == 2)
}

@Test func streamingJobTrainsOnAndUploadsItsGroup() async throws {
  let s = setup()
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(sjob(s, 3))
  await s.agent.handle(sjob(s, 4))
  #expect(s.sent.get.map { [$0["type"], $0["round"]] } == [["probe_result", 1], ["result", 3], ["result", 4]])
  #expect(s.runtime.named.get["weights"]! == [["0.weight"], ["0.weight"]])
  #expect(s.sent.get.dropFirst().map { $0["samples"]?.int } == [8 + chunkRows, chunkRows])
  #expect(s.uploads.get[0] == TensorSet.encode([("0.weight", s.runtime.weights["0.weight"]!)])) // only the group goes up
}

@Test func mergeIsAppliedBeforeTheNextPart() async throws {
  // runs: 1 probe, 2 the first job, 3-4 the two-part job; a merge lands while part 1 trains
  let s = setup(onRun: { agent, ids, _ in { n in if n == 3 { _ = await agent.arrived(mergeMsg(ids, 3, 0.6)) } } })
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(sjob(s, 2))
  #expect(await s.agent.arrived(mergeMsg(s.ids, 2, 0.4)))
  await s.agent.handle(sjob(s, 3, s.parts))
  let log = s.log.get, starts = log.indices.filter { log[$0].hasPrefix("run-start") }
  let at = { (x: String) in log.firstIndex(of: x) ?? -1 }
  #expect(at("merge 0.4") < starts[2] && at("merge 0.6") > starts[2] && at("merge 0.6") < starts[3], "\(log)")
  let merged = s.sent.get.filter { $0["type"] == "merged" }
  #expect(merged == [["type": "merged", "round": 2, "step": 0], ["type": "merged", "round": 3, "step": 2]])
}

@Test func mergesWaitForTheFirstJobAfterAProbe() async throws {
  let s = setup(onRun: { agent, ids, _ in { n in if n == 2 { _ = await agent.arrived(mergeMsg(ids, 1, 0.4)) } } })
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(sjob(s, 2, s.parts))
  #expect(!s.log.get.contains("merge 0.4"))
  await s.agent.handle(sjob(s, 3))
  #expect(s.sent.get.filter { $0["type"] == "merged" } == [["type": "merged", "round": 1, "step": 0]])
}

@Test func mergeBeforeAProbeIsDroppedOneAfterIsKept() async throws { // Review Focus 1 of streaming
  let s = setup()
  #expect(await s.agent.arrived(mergeMsg(s.ids, 1, 0.1)))
  #expect(!(await s.agent.arrived(probe(s, 2))))
  _ = await s.agent.arrived(mergeMsg(s.ids, 2, 0.2))
  await s.agent.handle(probe(s, 2))
  await s.agent.handle(sjob(s, 3))
  await s.agent.handle(sjob(s, 4))
  #expect(!s.log.get.contains("merge 0.1") && s.log.get.contains("merge 0.2"))
}

@Test func streamingJobWithNothingToStreamFrom() async throws {
  let fresh = setup()
  await fresh.agent.handle(sjob(fresh, 1))
  #expect(fresh.sent.get.map { [$0["type"], $0["code"], $0["round"]] } == [["error", "no_weights", 1]])
  let broken = setup(Opts(runError: "GPU error: device lost"))
  await broken.agent.handle(probe(broken, 1))
  await broken.agent.handle(sjob(broken, 2))
  #expect(broken.sent.get.map { $0["code"] } == ["gpu_error", "no_weights"])
}

@Test func failedMergeDownloadStopsStreaming() async throws {
  let s = setup()
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(sjob(s, 2))
  _ = await s.agent.arrived(mergeMsg(s.ids, 2, 0.4, s.ids["badMerge"]))
  await s.agent.handle(sjob(s, 3))
  await s.agent.handle(sjob(s, 4))
  #expect(s.sent.get.dropFirst().map { [$0["type"], $0["round"], $0["code"]] } == [["result", 2, nil], ["error", 3, "hash_mismatch"], ["error", 4, "no_weights"]])
  #expect(s.uploads.get.count == 1)
  await s.agent.handle(probe(s, 5))
  await s.agent.handle(sjob(s, 6))
  #expect(s.types.last == "result")
}

@Test func refusedStreamingUploadIsNotAnError() async throws {
  let s = setup(Opts(uploadFails: 1))
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(sjob(s, 2))
  await s.agent.handle(sjob(s, 3))
  #expect(s.sent.get.map { [$0["type"], $0["round"]] } == [["probe_result", 1], ["result", 3]])
}

@Test func float16StreamingJobsUploadTheGroupsChange() async throws {
  let s = setup()
  await s.agent.handle(probe(s, 1))
  await s.agent.handle(sjob(s, 2, nil, ["result_kind": "change"]))
  #expect(s.runtime.named.get["changes"]! == [["0.weight"]] && s.runtime.reads.get["weights"] == 0)
}

@Test func helloFields() throws {
  let device = try #require(MTLCreateSystemDefaultDevice())
  let h = Hello.make(deviceId: "dev-1", name: "Mac", device: device, matmulInputs: .bfloat16, cacheBytes: 1 << 30, version: "1.0")
  #expect(h["type"] == "hello" && h["role"] == "device" && h["protocol"] == 6 && h["device_id"] == "dev-1" && h["name"] == "Mac")
  #expect(h["gpu"]?["vendor"] == "apple" && h["gpu"]?["description"]?.string == device.name && h["gpu"]?["is_fallback"] == false)
  #expect(h["gpu"]?["architecture"]?.string != nil)
  #expect(h["limits"]?["max_buffer_size"]?.int == device.maxBufferLength && h["limits"]?["max_storage_buffer_binding_size"]?.int != nil)
  #expect(h["machine"]?["platform"] == "macOS" && h["machine"]?["user_agent"] == "wgdt-ios/1.0")
  #expect((h["machine"]?["cores"]?.int ?? 0) > 0 && (h["machine"]?["memory_gb"]?.int ?? 0) > 0)
  #expect(h["cache_bytes"] == .number(Double(1 << 30)) && h["matmul_inputs"] == "bfloat16" && h["refusal"] == .null)
  #expect(Hello.cacheBytes() == Int(ProcessInfo.processInfo.physicalMemory / 8))
  let defaults = UserDefaults(suiteName: "wgdt-test-\(UUID())")!
  let id = Hello.deviceId(defaults)
  #expect(id.count >= 16 && Hello.deviceId(defaults) == id)
}

/// Review Focus 4: after the connection drops (the app went to the background), the client says hello again.
@Test func clientReconnectsAndSaysHelloAgain() async throws {
  final class FakeTransport: Transport, @unchecked Sendable {
    let sent: Box<[String]>, incoming: [String]
    let next = Box(0)
    init(sent: Box<[String]>, incoming: [String]) { self.sent = sent; self.incoming = incoming }
    func send(_ text: String) async throws { sent.with { $0.append(text) } }
    func receive() async throws -> String? {
      try await Task.sleep(for: .milliseconds(5))
      let k = next.with { $0 += 1; return $0 - 1 }
      return k < incoming.count ? incoming[k] : nil // nil: the connection closed
    }
    var closeCode: Int { 1006 }
    func close() {}
  }
  let sent = Box([String]()), connects = Box(0)
  let s = setup()
  let client = DeviceClient(agent: s.agent, hello: { ["type": "hello", "device_id": "d"] }, reconnectDelay: .milliseconds(10),
                            connect: {
                              let n = connects.with { $0 += 1; return $0 }
                              if n > 2 { throw CancellationError() }
                              return FakeTransport(sent: sent, incoming: [#"{"type":"welcome","accepted":true,"session_token":"t"}"#])
                            })
  await client.run()
  #expect(sent.get.filter { $0.contains("\"hello\"") }.count == 2)
  #expect(await client.token == "t")
}
