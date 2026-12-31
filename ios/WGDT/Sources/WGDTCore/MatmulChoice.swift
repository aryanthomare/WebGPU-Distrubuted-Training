import CryptoKit
import Foundation
import Metal

/// The matmul kernel a graph runs with on this device (device/autotune.js): timed as paired whole steps when the graph
/// loads, or remembered from an earlier load (`<cacheDir>/matmul.json`).
public struct MatmulChoice: Codable, Sendable {
  public let kernel: String
  public var tiledMs: Double? = nil
  public var reg8Ms: Double? = nil
  public var remembered = false
}

enum MatmulCache {
  /// SHA-256 hex of the GPU's name and every matmul shader for both kernels (autotune.js matmulKey): a change to the
  /// kernels, the lowering or the shapes never reuses an old choice.
  static func key(device: MTLDevice, codes: [String]) -> String {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.withoutEscapingSlashes]
    let text = (try? encoder.encode(["apple", device.name] + codes)) ?? Data()
    return SHA256.hash(data: text).map { String(format: "%02x", $0) }.joined()
  }

  static func get(_ dir: URL, _ key: String) -> String? {
    guard let data = try? Data(contentsOf: dir.appendingPathComponent("matmul.json")),
          let all = try? JSONDecoder().decode([String: [String: String]].self, from: data) else { return nil }
    return all[key]?["kernel"]
  }

  /// Remember (or with nil, forget) a choice; a failure only means it is timed again next load.
  static func set(_ dir: URL, _ key: String, _ kernel: String?) {
    let url = dir.appendingPathComponent("matmul.json")
    var all = (try? JSONDecoder().decode([String: [String: String]].self, from: Data(contentsOf: url))) ?? [:]
    all[key] = kernel.map { ["kernel": $0] }
    try? JSONEncoder().encode(all).write(to: url, options: .atomic)
  }
}

/// autotune.js timePairs: warm up with tiled steps for WARM_MS (settling n, the steps per submit), then time both
/// kernels back to back in pairs, alternating which goes first. Returns ms per step for each pair.
func timePairs(gpu: GPU, tiled: [Dispatch], reg8: [Dispatch], maxReps: Int) throws -> [(tiled: Double, reg8: Double)] {
  let warmMs = 300.0, sampleMs = 50.0, pairsWanted = 10, minPairs = 6, budgetMs = 8000.0
  let clock = { Date().timeIntervalSinceReferenceDate * 1000 }
  let timed = { (steps: [Dispatch], n: Int) throws -> Double in
    let t0 = clock()
    try gpu.run(Array(repeating: steps, count: n).flatMap { $0 })
    return clock() - t0
  }
  let start = clock()
  var n = 1
  while clock() - start < warmMs {
    if try timed(tiled, n) < sampleMs && 2 * n <= maxReps { n *= 2 }
  }
  var pairs: [(tiled: Double, reg8: Double)] = []
  while pairs.count < pairsWanted && !(pairs.count >= minPairs && clock() - start >= budgetMs) {
    var t = 0.0, r = 0.0
    if pairs.count % 2 == 0 { t = try timed(tiled, n); r = try timed(reg8, n) } else { r = try timed(reg8, n); t = try timed(tiled, n) }
    pairs.append((t / Double(n), r / Double(n)))
  }
  return pairs
}
