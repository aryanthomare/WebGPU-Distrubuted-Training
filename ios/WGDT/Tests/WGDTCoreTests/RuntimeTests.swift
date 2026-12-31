import Foundation
import Testing
@testable import WGDTCore

/// A fixture of fixtures/ir/<name>: graph, expected losses, and its weight / chunk / after sets (cases.js loadSpiralFixture).
struct Fixture {
  let ir: Data
  let expected: [String: Any]
  let sets: [String: [String: Tensor]]
  init(_ name: String) throws {
    let base = repo.appendingPathComponent("fixtures/ir/\(name)")
    ir = try Data(contentsOf: base.appendingPathComponent("graph.json"))
    expected = try JSONSerialization.jsonObject(with: Data(contentsOf: base.appendingPathComponent("expected.json"))) as! [String: Any]
    var sets: [String: [String: Tensor]] = [:]
    for set in ["weights", "consts", "probe", "chunk", "after_probe", "after_chunk"] {
      let url = base.appendingPathComponent("\(set).wgts")
      if FileManager.default.fileExists(atPath: url.path) { sets[set] = try TensorSet.decode(Data(contentsOf: url)) }
    }
    self.sets = sets
  }
  /// What setWeights takes: the weights, plus the graph's constants when it has any.
  var weights: [String: Tensor] { sets["weights"]!.merging(sets["consts"] ?? [:]) { a, _ in a } }
  var hyper: [String: Double] {
    var h = ["lr": expected["lr"] as! Double]
    if let seed = expected["seed"] as? Double { h["seed"] = seed }
    return h
  }
  var losses: [Double] { [expected["probe_loss"] as! Double] + (expected["chunk_losses"] as! [Double]) }
}

/// |got - want| <= 1e-4 * (1 + |want|): the decided verification tolerance.
func verifyClose(_ got: [Float], _ want: [Double], _ label: String, _ out: inout [String]) {
  guard got.count == want.count else { out.append("\(label): length \(got.count) != \(want.count)"); return }
  for i in want.indices where !(abs(Double(got[i]) - want[i]) <= 1e-4 * (1 + abs(want[i]))) {
    out.append("\(label)[\(i)]: got \(got[i]), want \(want[i])"); return
  }
}

func verifyWeights(_ got: [String: Tensor], _ want: [String: Tensor], _ label: String, _ out: inout [String]) {
  if Set(got.keys) != Set(want.keys) { out.append("\(label): keys \(got.keys.sorted()) != \(want.keys.sorted())") }
  for (n, w) in want { if let g = got[n] { verifyClose(g.float32Values(), w.float32Values().map(Double.init), "\(label) \(n)", &out) } }
}

/// The first `from..<to` rows of each tensor.
func rows(_ set: [String: Tensor], _ from: Int, _ to: Int) -> [String: Tensor] {
  set.mapValues { t in
    let per = t.shape.dropFirst().reduce(1, *) * (t.data.count / max(1, t.numel))
    return Tensor(dtype: t.dtype, shape: [to - from] + t.shape.dropFirst(), data: t.data.subdata(in: (from * per)..<(to * per)))
  }
}

func load(_ f: Fixture, matmul: String, cacheDir: URL? = nil, budget: Int? = nil) async throws -> Runtime {
  try await Runtime.load(ir: f.ir, kernels: JSKernels(source: .directory(deviceDir)), gpu: GPU(),
                         options: RuntimeOptions(matmul: matmul, cacheDir: cacheDir, memoryBudget: budget))
}

@Test(arguments: ["spiral_mlp", "mnist_mlp", "mnist_cnn", "gpt_tiny_adamw", "gpt_tiny_muon", "gpt_tiny_dropout"],
      ["tiled", "reg8", "auto"])
func scenariosMatchM3(_ name: String, _ matmul: String) async throws {
  let f = try Fixture(name)
  var bad: [String] = []
  for scenario in ["probe", "probe+chunk", "probe+parts"] {
    let rt = try await load(f, matmul: matmul)
    defer { rt.destroy() }
    try await rt.setWeights(f.weights)
    var losses = try await rt.runChunk(f.sets["probe"]!, hyper: f.hyper).losses
    if scenario == "probe" {
      verifyClose(losses, [f.losses[0]], "\(scenario) loss", &bad)
      verifyWeights(try await rt.readWeights(nil), f.sets["after_probe"]!, "\(scenario) after_probe", &bad)
      continue
    }
    let chunk = f.sets["chunk"]!, n = chunk.values.first!.shape[0], cut = 2 * (n / 5) // chunk_losses: 5 steps
    let parts = scenario == "probe+chunk" ? [chunk] : [rows(chunk, 0, cut), rows(chunk, cut, n)]
    for part in parts { losses += try await rt.runChunk(part, hyper: f.hyper).losses }
    verifyClose(losses, f.losses, "\(scenario) losses", &bad)
    verifyWeights(try await rt.readWeights(nil), f.sets["after_chunk"]!, "\(scenario) after_chunk", &bad)
    if matmul == "auto" { #expect(rt.matmulChoice.map { ["tiled", "reg8"].contains($0.kernel) } ?? true) }
  }
  #expect(bad == [])
}

@Test func autoRemembersItsChoice() async throws {
  let dir = FileManager.default.temporaryDirectory.appendingPathComponent("wgdt-\(UUID())")
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: dir) }
  let f = try Fixture("gpt_tiny_adamw")
  let first = try await load(f, matmul: "auto", cacheDir: dir)
  let choice = try #require(first.matmulChoice)
  #expect(!choice.remembered && choice.tiledMs != nil)
  first.destroy()
  let second = try await load(f, matmul: "auto", cacheDir: dir)
  #expect(second.matmulChoice?.remembered == true && second.matmulChoice?.kernel == choice.kernel)
  second.destroy()
}

@Test func sameBitsTwice() async throws {
  let f = try Fixture("gpt_tiny_adamw")
  var results: [[String: Data]] = []
  for _ in 0..<2 {
    let rt = try await load(f, matmul: "reg8")
    try await rt.setWeights(f.weights)
    _ = try await rt.runChunk(f.sets["chunk"]!, hyper: f.hyper)
    results.append(try await rt.readWeights(nil).mapValues(\.data))
    rt.destroy()
  }
  #expect(results[0] == results[1])
}

@Test func changesMatchM3() async throws {
  let f = try Fixture("spiral_mlp")
  let start = try TensorSet.decode(Data(contentsOf: transfer.appendingPathComponent("spiral_start.wgts")))
  let ref = try TensorSet.decode(Data(contentsOf: transfer.appendingPathComponent("spiral_change.wgts")))
  let rt = try await load(f, matmul: "tiled")
  defer { rt.destroy() }
  try await rt.setWeights(f.weights)
  await #expect { _ = try await rt.readChanges(nil) } throws: { "\($0)".contains("float16") }
  var scaled = start
  scaled["2.bias"]!.scaleExp = 3
  await #expect { try await rt.setWeights(scaled) } throws: { "\($0)".contains("scale") }
  try await rt.setWeights(start)
  for (name, t) in try await rt.readWeights(nil) { #expect(t.float32Values().map(\.bitPattern) == start[name]!.float32Values().map(\.bitPattern)) }
  _ = try await rt.runChunk(f.sets["probe"]!, hyper: f.hyper)
  _ = try await rt.runChunk(f.sets["chunk"]!, hyper: f.hyper)
  let changes = try await rt.readChanges(nil)
  #expect(rt.paramNames == ["0.weight", "0.bias", "2.weight", "2.bias"] && Set(changes.keys) == Set(rt.paramNames))
  var num = 0.0, den = 0.0
  for (name, c) in changes {
    #expect(c.wire == "float16" && c.shuffled && c.shape == ref[name]!.shape)
    let got = c.float32Values(), want = ref[name]!.float32Values()
    for i in want.indices { num += Double(got[i] - want[i]) * Double(got[i] - want[i]); den += Double(want[i] * want[i]) }
  }
  #expect((num / den).squareRoot() <= 0.05)
}

@Test func mergeBlendsAndKeepsState() async throws {
  let f = try Fixture("spiral_mlp")
  let rt = try await load(f, matmul: "tiled")
  try await rt.setWeights(f.weights)
  _ = try await rt.runChunk(f.sets["chunk"]!, hyper: f.hyper)
  let all = try await rt.readWeights(nil)
  #expect(Array(try await rt.readWeights(["2.weight"]).keys) == ["2.weight"])
  let own = all["0.bias"]!, g = (0..<own.numel).map { Float($0) * 0.01 - 0.3 }
  try await rt.merge(["0.bias": Tensor(dtype: "float32", shape: own.shape, data: g.withUnsafeBytes { Data($0) })], alpha: 0.25)
  let after = try await rt.readWeights(nil)
  #expect(after["0.bias"]!.float32Values() == zip(own.float32Values(), g).map { Float(0.25 * Double($0) + 0.75 * Double($1)) }) // one rounding, as runtime.js
  for k in ["0.weight", "2.weight", "2.bias"] { #expect(after[k]!.data == all[k]!.data) }
  await #expect { try await rt.merge(["nope": own], alpha: 0.5) } throws: { "\($0)".contains("nope") }
  rt.destroy()
  // optimizer state is untouched: a merge that changes nothing (alpha 1) leaves training exactly as without it
  let a = try Fixture("gpt_tiny_adamw")
  func losses(_ withMerge: Bool) async throws -> [Float] {
    let rt = try await load(a, matmul: "tiled")
    defer { rt.destroy() }
    try await rt.setWeights(a.weights)
    var l = try await rt.runChunk(a.sets["chunk"]!, hyper: a.hyper).losses
    if withMerge { try await rt.merge(try await rt.readWeights(Array(rt.paramNames.prefix(2))), alpha: 1) }
    l += try await rt.runChunk(a.sets["chunk"]!, hyper: a.hyper).losses
    return l
  }
  #expect(try await losses(false) == (try await losses(true)))
}

/// Review Focus 2: a graph too big for this GPU is refused with the browser's errors, never a crash.
@Test func tooBigIsLimitExceeded() async throws {
  // one batch input of 2^34 floats (64 GiB) times 2, its result the loss
  let ir: [String: Any] = ["format": "wgdt-ir", "version": 2, "batch_size": 1 << 20, "ops": ["aten.mul.Tensor"],
    "inputs": [["name": "x", "dtype": "float32", "shape": [1 << 20, 1 << 14], "role": "batch", "batch_name": "x"]],
    "nodes": [["name": "y", "op": "aten.mul.Tensor", "args": [["ref": "x"], 2], "kwargs": [:],
               "out": ["dtype": "float32", "shape": [1 << 20, 1 << 14]]]],
    "outputs": [["ref": "y", "role": "loss"]]]
  let huge = try JSONSerialization.data(withJSONObject: ir)
  await #expect { _ = try await Runtime.load(ir: huge, kernels: JSKernels(source: .directory(deviceDir)), gpu: GPU(), options: RuntimeOptions(matmul: "tiled")) }
    throws: { if case RuntimeError.limitExceeded(let m) = $0 { return m.contains("more than this GPU's limit") } else { return false } }
  await #expect { _ = try await load(Fixture("gpt_tiny_adamw"), matmul: "tiled", budget: 1 << 16) }
    throws: { if case RuntimeError.outOfMemory(let m) = $0 { return m.contains("out-of-memory") } else { return false } }
}
