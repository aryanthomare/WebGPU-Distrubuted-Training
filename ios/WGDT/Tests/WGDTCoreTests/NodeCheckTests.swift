import Foundation
import Testing
@testable import WGDTCore

let transfer = repo.appendingPathComponent("fixtures/transfer")

/// float16Values in device/encoding.js, for one value (node prints it; the app's decode must give the same bits).
func nodeFloat16Values(_ bits: [UInt16], _ scaleExp: Int) throws -> [UInt32] {
  let p = Process(), out = Pipe()
  p.executableURL = URL(fileURLWithPath: "/usr/bin/env")
  p.arguments = ["node", "--input-type=module", "-e", """
    import { float16Values } from './encoding.js';
    const v = float16Values(Uint16Array.from(JSON.parse(process.argv[1])), Number(process.argv[2]));
    process.stdout.write(JSON.stringify(Array.from(new Uint32Array(v.buffer))));
    """, "\(bits)", "\(scaleExp)"]
  p.currentDirectoryURL = deviceDir
  var env = ProcessInfo.processInfo.environment
  env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + (env["PATH"] ?? "")
  p.environment = env
  p.standardOutput = out
  try p.run()
  let data = out.fileHandleForReading.readDataToEndOfFile()
  p.waitUntilExit()
  return try JSONDecoder().decode([UInt32].self, from: data)
}

@Test func encodingVectors() throws {
  // fixtures/transfer/sets.json: the host's float16 sets, their bits, scales and planes (as device/tests/encoding.test.js)
  let sets = try JSONSerialization.jsonObject(with: Data(contentsOf: transfer.appendingPathComponent("sets.json"))) as! [String: [String: [String: Any]]]
  var checked = 0
  for (file, want) in sets {
    let set = try TensorSet.decode(Data(contentsOf: transfer.appendingPathComponent(file)))
    for (name, w) in want {
      let t = try #require(set[name], "\(file) \(name)")
      #expect(t.dtype == "float32" && t.wire == "float16", "\(file) \(name)")
      #expect(t.shape == w["shape"] as! [Int], "\(file) \(name)")
      #expect(t.float16Bits() == (w["bits"] as! [Int]).map { UInt16($0) }, "\(file) \(name)")
      #expect(t.shuffled == ((w["shuffle"] as? Int) == 2), "\(file) \(name)")
      #expect(t.scaleExp == (w["scale_exp"] as? Int ?? 0), "\(file) \(name)")
      let values = t.float32Values().map(\.bitPattern)
      #expect(values == (try nodeFloat16Values(t.float16Bits(), t.scaleExp)), "\(file) \(name) values")
      checked += 1
    }
  }
  #expect(checked > 5)
  let mixed = try TensorSet.decode(Data(contentsOf: transfer.appendingPathComponent("mixed.wgts")))
  #expect(mixed["full"]?.wire == nil && mixed["full"]?.float32Values() == [Float(0.1), 3])
  #expect(mixed["y"]?.dtype == "int64" && mixed["y"]?.int32Values() == [3, -1])
  // f16_vectors.json: every case's float16 bits decode as float16Values does
  let doc = try JSONSerialization.jsonObject(with: Data(contentsOf: transfer.appendingPathComponent("f16_vectors.json"))) as! [String: Any]
  for c in doc["cases"] as! [[String: Any]] {
    let bits = (c["bits"] as! [Int]).map { UInt16($0) }
    #expect(TensorSet.float16Values(bits, scaleExp: 0).map(\.bitPattern) == (try nodeFloat16Values(bits, 0)))
  }
  #expect(throws: TensorSetError.self) { try TensorSet.decode(Data("WGTX".utf8) + Data(count: 8)) }
}

/// Every node of a fixture graph (fixtures/ir/<name>) on the GPU against M3's probe step, as runRealNodes does.
@Test(arguments: ["ops_maths", "ops_reductions", "ops_indexing", "ops_images", "ops_noise", "ops_layers", "ops_losses",
                  "ops_fourier", "ops_zoo", "cnn_zoo", "image_zoo", "sequence_zoo", "transformer_zoo"],
      ["tiled", "reg8"])
func familiesMatchM3(_ family: String, _ matmul: String) throws {
  let kernels = try JSKernels(source: .directory(deviceDir))
  let (count, mismatches) = try checkFamily(fixtureDir: repo.appendingPathComponent("fixtures/ir/\(family)"), kernels: kernels,
                                            gpu: GPU(), matmul: matmul)
  #expect(count > 50)
  #expect(mismatches.map(\.message) == [])
}
