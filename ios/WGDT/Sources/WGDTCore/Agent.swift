import Foundation

/// What the agent needs of a runtime (Runtime; tests use a fake).
public protocol AgentRuntime: AnyObject, Sendable {
  var matmulChoice: MatmulChoice? { get }
  /// state_dict order: the order weights and changes are uploaded in (spec/encoding.md).
  var paramNames: [String] { get }
  func setWeights(_ weights: [String: Tensor]) async throws
  func runChunk(_ chunk: [String: Tensor], hyper: [String: Double]) async throws -> ChunkResult
  func readWeights(_ names: [String]?) async throws -> [String: Tensor]
  func readChanges(_ names: [String]?) async throws -> [String: Tensor]
  func merge(_ tensors: [String: Tensor], alpha: Double) async throws
  func destroy()
}

extension Runtime: AgentRuntime {}

/// An error with the code the host gets for it (spec/protocol.md, error codes).
public struct AgentError: Error, CustomStringConvertible {
  public let code, message: String
  public var description: String { message }
}

/// device/agent/agent.js codeFor: a plain error's code from its message.
func codeFor(_ message: String) -> String {
  if message.hasPrefix("unsupported ops") { return "unsupported_ops" }
  if message.contains("too many steps") || message.contains("maxBufferSize") { return "limit_exceeded" }
  return "gpu_error"
}

/// The M8 device agent's protocol logic, as device/agent/agent.js (whose comments say why each step is as it is).
/// Network and GPU are injected. The caller hands every message to `arrived` as it comes and, when that returns
/// false, to `handle`, one message at a time, in order (DeviceClient). An actor: `arrived` runs while `handle` awaits
/// the GPU, as the browser's event loop runs it between a job's awaits.
public actor Agent {
  public typealias Send = @Sendable (JSONValue) -> Void
  let send: Send, status: Send
  let getObject: @Sendable (String) async throws -> Data
  /// POST /upload/<round> with a Content-Type (nil: none); returns the weights ID.
  let upload: @Sendable (Int, Data, String?) async throws -> String
  let loadRuntime: @Sendable (Data) async throws -> AgentRuntime
  let cacheBytes: Int

  private var held: [String: (round: Int?, task: Task<Data, Error>)] = [:] // prefetched downloads
  private var cached: (id: String, weights: [String: Tensor])? // the latest probe's weights, if they fit cacheBytes
  private var graphId: String?
  private var batchSize = 0
  private var runtime: AgentRuntime?
  private var probedRound: Int?
  private var streamFrom = false, firstJob = false
  private var merges: [(round: JSONValue, alpha: Double, task: Task<Data, Error>)] = []

  public init(send: @escaping Send, getObject: @escaping @Sendable (String) async throws -> Data,
              upload: @escaping @Sendable (Int, Data, String?) async throws -> String,
              loadRuntime: @escaping @Sendable (Data) async throws -> AgentRuntime, status: @escaping Send = { _ in },
              cacheBytes: Int = 0) {
    self.send = send
    self.getObject = getObject
    self.upload = upload
    self.loadRuntime = loadRuntime
    self.status = status
    self.cacheBytes = cacheBytes
  }

  static func isOutOfMemory(_ e: Error) -> Bool { if case RuntimeError.outOfMemory = e { true } else { false } }

  /// `prefetch` and `merge` are handled at once (true); a `probe` or `welcome` drops the merges that came before it.
  public func arrived(_ msg: JSONValue) -> Bool {
    switch msg["type"]?.string {
    case "prefetch":
      prefetch(msg)
      return true
    case "merge":
      let id = msg["weights_id"]?.string ?? ""
      merges.append((msg["round"] ?? .null, msg["alpha"]?.double ?? 0, Task { try await self.fetchVerified(id) }))
      return true
    case "probe", "welcome":
      merges = []
      return false
    default:
      return false
    }
  }

  private func applyMerges(_ runtime: AgentRuntime, step: Int) async throws {
    while !merges.isEmpty {
      let m = merges.removeFirst()
      try await runtime.merge(TensorSet.decode(await m.task.value), alpha: m.alpha)
      send(["type": "merged", "round": m.round, "step": .number(Double(step))])
    }
  }

  /// Download an object and check its SHA-256; a failed download or hash check is retried once.
  nonisolated func fetchVerified(_ id: String) async throws -> Data {
    var why = ""
    for _ in 0..<2 {
      do {
        let bytes = try await getObject(id)
        if TensorSet.contentId(bytes) == id { return bytes }
        why = "hash mismatch"
      } catch {
        if Self.isOutOfMemory(error) { throw error } // not a bad download: the caller's retry
        why = "\(error)"
      }
    }
    throw AgentError(code: "hash_mismatch", message: "object \(id) failed twice (\(why))")
  }

  /// Start downloading the next job's probe batch and first chunk part, replacing held data except the running job's.
  public func prefetch(_ msg: JSONValue) {
    held = held.filter { $0.value.round == probedRound }
    for case let id? in [msg["batch_id"]?.string, msg["chunk_ids"]?[0]?.string] {
      held[id] = (msg["round"]?.int, Task { try await self.fetchVerified(id) })
    }
  }

  private func take(_ id: String) async throws -> Data {
    if let h = held.removeValue(forKey: id) {
      do { return try await h.task.value } catch { if Self.isOutOfMemory(error) { throw error } }
    }
    return try await fetchVerified(id)
  }

  public func handle(_ msg: JSONValue) async {
    do {
      switch msg["type"]?.string {
      case "probe":
        do { try await probe(msg) } catch let e where Self.isOutOfMemory(e) {
          forget() // out of memory: free what we hold and try once more (protocol.md)
          try await probe(msg)
        }
      case "job": try await job(msg)
      case "welcome", "run_state":
        if msg["type"] == "welcome" { forget(); streamFrom = false }
        status(msg)
      default: break
      }
    } catch {
      report(msg["round"] ?? .null, error)
    }
  }

  private static func hyper(_ msg: JSONValue) -> [String: Double] {
    if case .object(let o)? = msg["hyper"] { o.compactMapValues(\.double) } else { [:] }
  }

  private func probe(_ msg: JSONValue) async throws {
    probedRound = nil
    streamFrom = false
    let graph = msg["graph_id"]?.string ?? ""
    if graph != graphId || runtime == nil {
      dropRuntime()
      let ir = try await fetchVerified(graph)
      batchSize = ((try? JSONSerialization.jsonObject(with: ir)) as? [String: Any])?["batch_size"] as? Int ?? 0
      runtime = try await loadRuntime(ir)
      graphId = graph
    }
    guard let rt = runtime else { return }
    let weightsId = msg["weights_id"]?.string ?? ""
    var weights = cached?.id == weightsId ? cached?.weights : nil
    if weights == nil {
      cached = nil // one set at a time
      let bytes = try await fetchVerified(weightsId)
      let w = try TensorSet.decode(bytes)
      if bytes.count <= cacheBytes { cached = (weightsId, w) }
      weights = w
    }
    let batch = try TensorSet.decode(await take(msg["batch_id"]?.string ?? ""))
    try await rt.setWeights(weights!)
    let r = try await rt.runChunk(batch, hyper: Self.hyper(msg))
    probedRound = msg["round"]?.int
    streamFrom = true
    firstJob = true
    let round = msg["round"] ?? .null, loss = JSONValue.number(Double(r.losses.first ?? .nan))
    var out: [String: JSONValue] = ["type": "probe_result", "round": round, "gpu_ms": .number(r.gpuMs), "loss": loss]
    if let c = rt.matmulChoice {
      out["matmul"] = ["kernel": .string(c.kernel), "tiled_ms": c.tiledMs.map { .number($0) } ?? .null,
                       "reg8_ms": c.reg8Ms.map { .number($0) } ?? .null, "remembered": .bool(c.remembered)]
    }
    send(.object(out))
    status(["type": "probe", "round": round, "loss": loss, "gpu_ms": .number(r.gpuMs)])
  }

  private func job(_ msg: JSONValue) async throws {
    let stream = msg["stream"]?.bool == true, round = msg["round"]?.int ?? -1
    if stream {
      if !streamFrom { throw AgentError(code: "no_weights", message: "no weights to stream from (no probe since the last error)") }
    } else if round != probedRound { return } // stale, or its probe failed
    guard let rt = runtime else { return }
    let first = firstJob
    let group = stream ? msg["group"]?.array?.compactMap(\.string) : nil
    let ids = msg["chunk_ids"]?.array?.compactMap(\.string) ?? []
    var losses: [Float] = [], steps = 0, gpuMs = 0.0
    var next: Task<Data, Error>? = ids.isEmpty ? nil : Task { try await self.take(ids[0]) } // the next part downloads while one trains
    for i in ids.indices {
      let bytes = try await next!.value
      if i + 1 < ids.count { next = Task { try await self.take(ids[i + 1]) } }
      if stream && !first { try await applyMerges(rt, step: losses.count) }
      let r = try await rt.runChunk(TensorSet.decode(bytes), hyper: Self.hyper(msg))
      losses += r.losses
      steps += r.steps
      gpuMs += r.gpuMs
    }
    firstJob = false
    // read outside the upload's do, so a non-finite change is reported, not taken for a refused upload
    let changes = msg["result_kind"]?.string == "change" ? try await rt.readChanges(group) : nil
    let weightsId: String
    do {
      var tensors = changes ?? [:]
      if changes == nil { tensors = try await rt.readWeights(group) }
      let order = rt.paramNames.filter { tensors[$0] != nil }
      guard order.count == tensors.count else { throw RuntimeError.invalid("result has tensors outside the state_dict") }
      let set = TensorSet.encode(order.map { ($0, tensors[$0]!) })
      weightsId = msg["upload_encoding"]?.string == "gzip"
        ? try await upload(round, TensorSet.gzip(set), "application/gzip")
        : try await upload(round, set, nil)
    } catch {
      status(["type": "upload_failed", "round": .number(Double(round)), "message": .string("\(error)")]) // not a GPU fault
      return
    }
    let b = batchSize
    send(["type": "result", "round": .number(Double(round)), "weights_id": .string(weightsId),
          "samples": .number(Double((first ? b : 0) + steps * b)), "losses": .array(losses.map { .number(Double($0)) }),
          "gpu_ms": .number(gpuMs)])
    status(["type": "job", "round": .number(Double(round)), "steps": .number(Double(steps)), "gpu_ms": .number(gpuMs),
            "loss": losses.last.map { .number(Double($0)) } ?? .null])
  }

  private func forget() {
    cached = nil
    held.removeAll()
  }

  private func dropRuntime() {
    runtime?.destroy()
    runtime = nil
    graphId = nil
  }

  private func report(_ round: JSONValue, _ e: Error) {
    let message = "\(e)"
    let code: String
    switch e {
    case let a as AgentError: code = a.code
    case let r as RuntimeError:
      switch r {
      case .outOfMemory, .limitExceeded: code = "limit_exceeded"
      case .unsupportedOps: code = "unsupported_ops"
      case .nonFinite: code = "non_finite"
      case .gpu: code = "gpu_error"
      case .invalid: code = codeFor(message)
      }
    default: code = codeFor(message)
    }
    var err: [String: JSONValue] = ["type": "error", "code": .string(code), "round": round, "message": .string(message)]
    if code == "unsupported_ops" {
      let list = message.replacingOccurrences(of: #"^unsupported ops:\s*"#, with: "", options: .regularExpression)
      err["detail"] = ["ops": .array(list.components(separatedBy: ",").map { .string($0.trimmingCharacters(in: .whitespaces)) })]
    }
    if code == "gpu_error" { dropRuntime() } // the next probe starts from a fresh runtime
    probedRound = nil
    streamFrom = false
    merges = []
    send(.object(err))
    status(.object(err))
  }
}
