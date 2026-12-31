import Foundation
import Metal
import WgdtNaga

/// One WGSL kernel as Metal source: `@group(0) @binding(i)` is `[[buffer(i)]]`; the byte sizes of the bindings in
/// `sizes` (one UInt32 each, in that order) go in the buffer at index `buffers`.
public struct MSLKernel: Sendable {
  public let source: String
  public let entry: String
  public let workgroup: MTLSize
  public let sizes: [UInt32]
  /// Bytes of threadgroup memory at each index (Metal allocates it only when the encoder sets these).
  public let threadgroup: [Int]
}

public struct NagaError: Error, CustomStringConvertible {
  public let message: String
  public var description: String { message }
}

public enum Naga {
  public static func translate(_ wgsl: String, buffers: Int) throws -> MSLKernel {
    let r = wgdt_wgsl_to_msl(wgsl, UInt32(buffers))
    defer { wgdt_free(r) }
    if let error = r.error { throw NagaError(message: String(cString: error)) }
    guard let msl = r.msl, let entry = r.entry else { throw NagaError(message: "naga returned no source") }
    let w = r.workgroup
    let sizes = r.n_sizes == 0 ? [] : Array(UnsafeBufferPointer(start: r.sizes, count: Int(r.n_sizes)))
    let threadgroup = (0..<Int(r.n_threadgroup)).map { Int(r.threadgroup[$0]) }
    return MSLKernel(source: String(cString: msl), entry: String(cString: entry),
                     workgroup: MTLSize(width: Int(w.0), height: Int(w.1), depth: Int(w.2)), sizes: sizes, threadgroup: threadgroup)
  }
}
