import Foundation
import Testing
@testable import WGDTCore

/// The repo's root on the Mac (~/wgdt-ios): this file is ios/WGDT/Tests/WGDTCoreTests/KernelsTests.swift.
let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
  .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
let deviceDir = repo.appendingPathComponent("device")

/// What node prints for prepareGraph(ir, { matmul }) on the same graph: the reference the app must match exactly.
func nodePrepare(_ graph: URL, matmul: String) throws -> String {
  let p = Process(), out = Pipe()
  p.executableURL = URL(fileURLWithPath: "/usr/bin/env")
  p.arguments = ["node", "--input-type=module", "-e", """
    import { readFileSync } from 'node:fs'; import { prepareGraph } from './prepare.js';
    process.stdout.write(JSON.stringify(prepareGraph(JSON.parse(readFileSync(process.argv[1], 'utf8')), { matmul: process.argv[2] })));
    """, graph.path, matmul]
  p.currentDirectoryURL = deviceDir
  var env = ProcessInfo.processInfo.environment
  env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + (env["PATH"] ?? "")
  p.environment = env
  p.standardOutput = out
  try p.run()
  let data = out.fileHandleForReading.readDataToEndOfFile()
  p.waitUntilExit()
  return String(decoding: data, as: UTF8.self)
}

@Test(arguments: ["spiral_mlp", "gpt_tiny_adamw"])
func prepareMatchesNode(_ name: String) throws {
  let graph = repo.appendingPathComponent("fixtures/ir/\(name)/graph.json")
  let kernels = try JSKernels(source: .directory(deviceDir))
  let ours = try kernels.prepareJSON(irJSON: Data(contentsOf: graph), matmul: "tiled")
  #expect(ours == (try nodePrepare(graph, matmul: "tiled")))
  let prepared = try kernels.prepare(irJSON: Data(contentsOf: graph), matmul: "tiled")
  #expect(!prepared.parts.isEmpty && prepared.parts.allSatisfy { prepared.metas[$0.out] != nil })
}

@Test func unsupportedOpMessage() throws {
  let graph = repo.appendingPathComponent("fixtures/ir/spiral_mlp/graph.json")
  var ir = try JSONSerialization.jsonObject(with: Data(contentsOf: graph)) as! [String: Any]
  ir["ops"] = (ir["ops"] as! [String]) + ["aten.fake.default"]
  let kernels = try JSKernels(source: .directory(deviceDir))
  #expect { try kernels.prepare(irJSON: JSONSerialization.data(withJSONObject: ir), matmul: "tiled") } throws: { error in
    (error as? JSError)?.message == "unsupported ops: aten.fake.default"
  }
}

@Test func loadTimeReported() throws {
  let graph = repo.appendingPathComponent("fixtures/bench/nanogpt-char_b64.json")
  let start = Date()
  let kernels = try JSKernels(source: .directory(deviceDir))
  let prepared = try kernels.prepare(irJSON: Data(contentsOf: graph), matmul: "reg8")
  let seconds = Date().timeIntervalSince(start)
  print("nanogpt-char_b64: \(prepared.parts.count) parts prepared in \(String(format: "%.2f", seconds)) s")
  #expect(seconds < 30)
}
