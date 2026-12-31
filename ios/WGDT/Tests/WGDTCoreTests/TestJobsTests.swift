// Test mode (M12): jobs from the bench queue, against a fake queue that serves the repo's files.
import CryptoKit
import Foundation
import Metal
import Testing
@testable import WGDTCore

final class FakeQueue: TestHost, @unchecked Sendable {
  let jobs: Box<[JSONValue]>, results = Box([JSONValue]())
  /// Served paths that are other repo files (a bench graph made from a fixture).
  let aliases: [String: String]
  /// Called on each device module as it is served: what a change on the host between two jobs looks like.
  let edit: Box<@Sendable (String, String) -> String> = Box({ _, text in text })
  let moduleFetches = Box(0)
  init(_ jobs: [JSONValue], aliases: [String: String] = [:]) { self.jobs = Box(jobs); self.aliases = aliases }

  func next() async throws -> JSONValue? { jobs.with { $0.isEmpty ? nil : $0.removeFirst() } }
  func post(_ result: JSONValue) async throws { results.with { $0.append(result) } }
  func file(_ path: String) async throws -> Data {
    let url = repo.appendingPathComponent(aliases[path] ?? path)
    guard let data = try? Data(contentsOf: url) else { throw HostError(description: "GET /\(path): 404") }
    return data
  }
  func modules() async throws -> ModuleSource {
    moduleFetches.with { $0 += 1 }
    let edit = edit.get
    return try await ModuleSource.fetch { path in
      edit(path, String(decoding: try await self.file(path), as: UTF8.self))
    }
  }
}

func runJobs(_ q: FakeQueue) async throws -> [JSONValue] {
  let agent = TestAgent(host: q, gpu: try GPU())
  while await agent.step() {}
  return q.results.get
}

let spiralGraph = ["fixtures/bench/spiral.json": "fixtures/ir/spiral_mlp/graph.json"]

@Test func benchJob() async throws {
  let q = FakeQueue([["id": 1, "graph": "spiral.json", "steps": 4, "matmul": "tiled"]], aliases: spiralGraph)
  let r = try await runJobs(q)[0]
  #expect(r["error"] == nil, "\(r)")
  #expect(r["job"]?["id"] == 1 && (r["stepMs"]?.double ?? 0) > 0 && (r["gflops"]?.double ?? 0) > 0)
  #expect((r["flops"]?.double ?? 0) > 0 && (r["kernels"]?.int ?? 0) > 0 && (r["plannedBytes"]?.int ?? 0) > 0)
  #expect(r["losses"]?.array?.count == 4 && (r["loadMs"]?.double ?? 0) > 0)
  #expect(r["matmulChoice"] == .null) // only "auto" chooses, as in the browser
  let auto = try await runJobs(FakeQueue([["graph": "spiral.json"]], aliases: spiralGraph))[0]
  #expect(["tiled", "reg8"].contains(auto["matmulChoice"]?["kernel"]?.string), "\(auto)")
  let ops = r["byOp"]?.array ?? []
  #expect(!ops.isEmpty && ops.allSatisfy { ($0["ms"]?.double ?? -1) >= 0 && ($0["n"]?.int ?? 0) > 0 && $0["op"]?.string != nil })
  #expect(ops.contains { $0["op"] == "optimizer (writes params/state)" })
  let bf16 = try await runJobs(FakeQueue([["id": 2, "graph": "spiral.json", "matmul": "bfloat16"]], aliases: spiralGraph))[0]
  #expect(bf16["error"] == nil && bf16["matmulInputs"] == "bfloat16", "\(bf16)")
}

@Test func checkJobs() async throws {
  let r = try await runJobs(FakeQueue([["id": 1, "graph": "check", "kind": "check", "fixture": "ops_losses", "matmul": "tiled"],
                                       ["id": 2, "graph": "check", "kind": "check", "fixture": "spiral_mlp", "matmul": "reg8"]]))
  #expect(r[0]["error"] == nil && r[0]["mismatches"] == [] && (r[0]["nodes"]?.int ?? 0) > 0, "\(r[0])")
  #expect(r[1]["error"] == nil && r[1]["mismatches"] == [] && r[1]["scenario"] == "probe+chunk", "\(r[1])")
}

@Test func matmulJobs() async throws {
  let job = { (kernel: String, split: Int) -> JSONValue in
    ["graph": "matmul", "kind": "matmul", "M": 96, "K": 320, "N": 80, "kernel": .string(kernel), "split": .number(Double(split))]
  }
  let r = try await runJobs(FakeQueue([job("tiled", 1), job("reg8", 1), job("tiled", 2), job("bfloat16", 1), job("bfloat16", 2)]))
  for (i, res) in r.enumerated() {
    #expect(res["error"] == nil && (res["ms"]?.double ?? 0) > 0 && (res["tflops"]?.double ?? 0) > 0, "\(res)")
    #expect((res["off"]?.double ?? 1) < (i >= 3 ? 1e-2 : 1e-5), "\(res)") // bfloat16 inputs: ~2^-8 relative
  }
}

let doubler = """
#include <metal_stdlib>
using namespace metal;
constant uint scale [[function_constant(0)]];
kernel void k(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = out[i] * scale + i; }
"""

@Test func mslJob() async throws {
  let r = try await runJobs(FakeQueue([["graph": "msl", "kind": "msl", "source": .string(doubler), "entry": "k",
    "constants": [["index": 0, "type": "uint", "value": 3]], "buffers": [["bytes": 64, "fill": "index"]],
    "grid": [1, 1, 1], "group": [16, 1, 1], "reps": 5]]))[0]
  #expect(r["error"] == nil && (r["ms"]?.double ?? 0) > 0, "\(r)")
  let want = (0..<16).map { UInt32($0) * 3 + UInt32($0) }.withUnsafeBytes { Data($0) } // index fill, one dispatch
  #expect(r["checksums"] == [.string(SHA256.hash(data: want).map { String(format: "%02x", $0) }.joined())])
}

@Test func badMSLIsAnError() async throws { // Review Focus 5: the full message, and the queue keeps going
  let r = try await runJobs(FakeQueue([["graph": "msl", "kind": "msl", "source": "kernel void k( { nope", "entry": "k",
    "buffers": [["bytes": 4]], "grid": [1, 1, 1], "group": [1, 1, 1]],
    ["graph": "msl", "kind": "msl", "source": .string(doubler), "entry": "k", "constants": [["index": 0, "type": "uint", "value": 1]],
     "buffers": [["bytes": 4]], "grid": [1, 1, 1], "group": [1, 1, 1]]]))
  #expect(r.count == 2 && r[0]["error"]?.string?.contains("error") == true && r[0]["job"]?["kind"] == "msl", "\(r)")
  #expect(r[1]["error"] == nil && r[1]["checksums"]?.array?.count == 1, "\(r)")
}

@Test func missingGraphIsAnError() async throws {
  let r = try await runJobs(FakeQueue([["graph": "nope.json"], ["graph": "spiral.json", "matmul": "tiled"]], aliases: spiralGraph))
  #expect(r[0]["error"]?.string?.contains("404") == true && r[0]["error"]?.string?.contains("nope.json") == true, "\(r[0])")
  #expect(r[1]["error"] == nil && r[1]["stepMs"] != nil)
  let odd = try await runJobs(FakeQueue([["graph": "x", "kind": "frobnicate"]]))
  #expect(odd[0]["error"]?.string?.contains("frobnicate") == true)
}

@Test func freshCodeEachJob() async throws {
  let check: JSONValue = ["graph": "check", "kind": "check", "fixture": "spiral_mlp", "matmul": "tiled"]
  let q = FakeQueue([check])
  let agent = TestAgent(host: q, gpu: try GPU())
  #expect(await agent.step())
  q.edit.with { $0 = { path, text in path == "device/prepare.js" ? text + "\nthrow new Error('the host changed prepare.js');" : text } }
  q.jobs.with { $0.append(check) }
  #expect(await agent.step())
  #expect(!(await agent.step())) // nothing queued
  let r = q.results.get
  #expect(r[0]["error"] == nil && r[1]["error"]?.string?.contains("the host changed prepare.js") == true, "\(r)")
  #expect(q.moduleFetches.get == 2)
}

func footprintMB() -> Double {
  var info = task_vm_info_data_t()
  var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
  _ = withUnsafeMutablePointer(to: &info) {
    $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
  }
  return Double(info.phys_footprint) / 1048576
}

/// The app polls all day, and each job makes a JavaScript engine: a finished job's memory must be freed.
@Test func finishedJobsFreeTheirMemory() async throws {
  let job: JSONValue = ["graph": "nope.json"] // loads the device code, then fails
  let q = FakeQueue(Array(repeating: job, count: 60)), agent = TestAgent(host: q, gpu: try GPU())
  for _ in 0..<10 { _ = await agent.step() }
  let before = footprintMB()
  for _ in 0..<50 { _ = await agent.step() }
  let grown = footprintMB() - before
  print("50 jobs grew the process by \(grown) MB")
  #expect(q.results.get.count == 60 && grown < 10, "grew by \(grown) MB")
}

@Test func timingAKernelStopsAtTheTarget() throws {
  // bench_mlp's matmuls ran 8192 dispatches per op, minutes of GPU time, before a job could report
  let gpu = try GPU()
  let k = try Naga.translate("""
    @group(0) @binding(0) var<storage, read_write> out: array<f32>;
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
      var x = f32(g.x);
      for (var k = 0u; k < 20000u; k++) { x = x * 0.999 + 1.0; }
      out[g.x] = x;
    }
    """, buffers: 1)
  let out = try gpu.buffer(bytes: 4 * 64 * 4096)
  let d = Dispatch(pipeline: try gpu.compile(k), buffers: [out], sizes: try gpu.sizes(k, [out]),
                   grid: MTLSize(width: 4096, height: 1, depth: 1), group: k.workgroup, label: "heavy", op: "heavy")
  let once = try gpu.time([d], reps: 1), start = Date()
  let ms = try gpu.time([d], target: 50, limit: 8192)
  #expect(ms > 0)
  #expect(once * 8192 > 5000, "the kernel is too light for this test: \(once) ms")
  #expect(Date().timeIntervalSince(start) < 2)
}
