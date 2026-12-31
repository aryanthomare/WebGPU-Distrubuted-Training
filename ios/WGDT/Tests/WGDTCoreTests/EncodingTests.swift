import Foundation
import Testing
@testable import WGDTCore

func runTool(_ args: [String], stdin: Data? = nil) throws -> Data {
  let p = Process(), out = Pipe(), inp = Pipe()
  p.executableURL = URL(fileURLWithPath: "/usr/bin/env")
  p.arguments = args
  p.currentDirectoryURL = deviceDir
  var env = ProcessInfo.processInfo.environment
  env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:" + (env["PATH"] ?? "")
  p.environment = env
  p.standardOutput = out
  if stdin != nil { p.standardInput = inp }
  try p.run()
  if let stdin { inp.fileHandleForWriting.write(stdin); try inp.fileHandleForWriting.close() }
  let data = out.fileHandleForReading.readDataToEndOfFile()
  p.waitUntilExit()
  return data
}

@Test func roundTripsEveryTransferVector() throws {
  for file in ["change_small.wgts", "spiral_change.wgts", "mixed.wgts", "mixed_plain.wgts", "spiral_start.wgts"] {
    let bytes = try Data(contentsOf: transfer.appendingPathComponent(file))
    let set = try TensorSet.decodeOrdered(bytes)
    let again = try TensorSet.decodeOrdered(TensorSet.encode(set))
    #expect(again.map(\.0) == set.map(\.0), "\(file)")
    for ((_, a), (_, b)) in zip(set, again) { #expect(a.data == b.data && a.shape == b.shape && a.dtype == b.dtype && a.wire == b.wire, "\(file)") }
  }
  // the host's change sets come back byte for byte (version 2, scale_exp always written)
  for file in ["change_small.wgts", "spiral_change.wgts"] {
    let bytes = try Data(contentsOf: transfer.appendingPathComponent(file))
    #expect(try TensorSet.encode(TensorSet.decodeOrdered(bytes)) == bytes, "\(file)")
  }
}

@Test func encodeMatchesTheBrowser() throws {
  let weights = repo.appendingPathComponent("fixtures/ir/spiral_mlp/weights.wgts")
  let js = try runTool(["node", "--input-type=module", "-e", """
    import { readFileSync } from 'node:fs'; import { decodeTensorSet, encodeTensorSet } from './encoding.js';
    process.stdout.write(encodeTensorSet(decodeTensorSet(readFileSync(process.argv[1]))));
    """, weights.path])
  let ours = try TensorSet.encode(TensorSet.decodeOrdered(Data(contentsOf: weights)))
  #expect(!js.isEmpty && ours == js)
}

/// fixtures/transfer/sizes.json "encode": host/transfer.py's scale and float16 bits of trained - start.
@Test func float16ChangesMatchTheHost() throws {
  let doc = try JSONSerialization.jsonObject(with: Data(contentsOf: transfer.appendingPathComponent("sizes.json"))) as! [String: Any]
  for (k, c) in (doc["encode"] as! [[String: Any]]).enumerated() {
    let trained = (c["trained"] as! [Int]).map { Float(bitPattern: UInt32($0)) }, start = (c["start"] as! [Int]).map { Float(bitPattern: UInt32($0)) }
    let change = zip(trained, start).map { $0 - $1 }
    let t = try #require(TensorSet.float16Change(change, shape: [change.count], planes: false))
    #expect(t.scaleExp == c["s"] as! Int, "case \(k) scale")
    #expect(t.float16Bits() == (c["bits"] as! [Int]).map { UInt16($0) }, "case \(k) bits")
  }
  let set = try TensorSet.encodeChange([("a", [1, -2, 0.5], [3]), ("z", [0, 0], [2])], shuffle: true)
  let back = try TensorSet.decodeOrdered(set)
  #expect(back.map(\.0) == ["a", "z"] && back[0].1.shuffled && back[0].1.float32Values() == [1, -2, 0.5] && back[1].1.scaleExp == 0)
  #expect(throws: RuntimeError.self) { try TensorSet.encodeChange([("bad", [.nan], [1])], shuffle: true) }
}

@Test func gzipInflatesInPython() throws {
  let bytes = try Data(contentsOf: transfer.appendingPathComponent("spiral_change.wgts"))
  for input in [bytes, Data(), Data(repeating: 7, count: 200_000)] {
    let back = try runTool(["python3", "-c", "import gzip, sys; sys.stdout.buffer.write(gzip.decompress(sys.stdin.buffer.read()))"],
                           stdin: TensorSet.gzip(input))
    #expect(back == input)
  }
}

@Test func contentIdMatchesTheHost() throws {
  let bytes = try Data(contentsOf: transfer.appendingPathComponent("spiral_change.wgts"))
  #expect(TensorSet.contentId(bytes) == "6e619feff2dfafcb22cdbeb6f1db37b9e574d507cbcee834e83645819b1120bd")
}
