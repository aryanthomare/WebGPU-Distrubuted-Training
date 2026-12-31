import Foundation
import Metal

public struct GPUError: Error, CustomStringConvertible {
  public let message: String
  public var description: String { message }
}

/// One kernel launch: `buffers` bound at [[buffer(i)]], `sizes` (the byte sizes naga's arrayLength reads) after them.
public struct Dispatch {
  public let pipeline: MTLComputePipelineState
  public let buffers: [MTLBuffer]
  public let sizes: MTLBuffer
  public let grid: MTLSize   // threadgroups
  public let group: MTLSize  // threads per threadgroup
  public let label: String
  public let op: String
  public var threadgroup: [Int] = [] // MSLKernel.threadgroup
}

public final class GPU: @unchecked Sendable { // Metal devices and queues are thread-safe
  public let device: MTLDevice
  public let queue: MTLCommandQueue

  public init() throws {
    guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else { throw GPUError(message: "no Metal device") }
    device = d
    queue = q
  }

  public func compile(_ k: MSLKernel) throws -> MTLComputePipelineState {
    let options = MTLCompileOptions()
    options.mathMode = .safe // IEEE float behaviour, as WebGPU gives the browser
    options.mathFloatingPointFunctions = .precise
    let library = try device.makeLibrary(source: k.source, options: options)
    guard let f = library.makeFunction(name: k.entry) else { throw GPUError(message: "no function \(k.entry) in the MSL") }
    return try device.makeComputePipelineState(function: f)
  }

  /// A shared buffer of max(4, bytes) bytes (WebGPU's smallest buffer, so arrayLength sees the same size).
  public func buffer(bytes: Int) throws -> MTLBuffer {
    guard let b = device.makeBuffer(length: max(4, bytes), options: .storageModeShared) else {
      throw GPUError(message: "out of memory: a buffer of \(bytes) bytes")
    }
    return b
  }

  public func buffer(_ data: Data) throws -> MTLBuffer {
    let b = try buffer(bytes: data.count)
    data.withUnsafeBytes { if let p = $0.baseAddress { b.contents().copyMemory(from: p, byteCount: data.count) } }
    return b
  }

  /// The sizes buffer for a kernel bound to `buffers`: the byte length of each binding naga asked for.
  public func sizes(_ k: MSLKernel, _ buffers: [MTLBuffer]) throws -> MTLBuffer {
    try buffer(k.sizes.withUnsafeBufferPointer { _ in Data(k.sizes.map { UInt32(buffers[Int($0)].length) }.withUnsafeBytes { Data($0) }) })
  }

  /// Run the dispatches in order in one command buffer and wait; a GPU error throws.
  public func run(_ dispatches: [Dispatch]) throws { _ = try submit(dispatches, reps: 1) }

  /// GPU ms per run of `dispatches`, run `reps` times in one command buffer.
  public func time(_ dispatches: [Dispatch], reps: Int) throws -> Double {
    let cb = try submit(dispatches, reps: reps)
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000 / Double(reps)
  }

  /// GPU ms per run of `dispatches`, repeated until a command buffer takes about `target` ms or holds `limit` dispatches.
  public func time(_ dispatches: [Dispatch], target: Double, limit: Int) throws -> Double {
    var reps = 1, ms = try time(dispatches, reps: 1)
    while ms * Double(reps) < target && 2 * reps * dispatches.count <= limit {
      reps *= 2
      ms = try time(dispatches, reps: reps)
    }
    return ms
  }

  private func submit(_ dispatches: [Dispatch], reps: Int) throws -> MTLCommandBuffer {
    guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { throw GPUError(message: "no command buffer") }
    for _ in 0..<reps {
      for d in dispatches {
        enc.setComputePipelineState(d.pipeline)
        for (i, b) in d.buffers.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
        enc.setBuffer(d.sizes, offset: 0, index: d.buffers.count)
        for (i, bytes) in d.threadgroup.enumerated() { enc.setThreadgroupMemoryLength(bytes, index: i) }
        enc.dispatchThreadgroups(d.grid, threadsPerThreadgroup: d.group)
      }
    }
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if let e = cb.error { throw GPUError(message: "\(dispatches.last.map { "\($0.label) (\($0.op))" } ?? ""): \(e.localizedDescription)") }
    return cb
  }
}
