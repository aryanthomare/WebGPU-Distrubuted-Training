import Foundation
import Metal
import Testing
@testable import WGDTCore

let resources = Bundle.module.resourceURL!.appendingPathComponent("Resources")

@Test func mulKernelTranslatesAndRuns() throws {
  // device/gpu.js generateNode for aten.mul.Tensor(x, 2) over 1,000 floats (Resources/mul.wgsl)
  let wgsl = try String(contentsOf: resources.appendingPathComponent("mul.wgsl"), encoding: .utf8)
  let kernel = try Naga.translate(wgsl, buffers: 2)
  #expect(kernel.sizes == [0, 1])
  let device = try #require(MTLCreateSystemDefaultDevice())
  let library = try device.makeLibrary(source: kernel.source, options: nil)
  let pipeline = try device.makeComputePipelineState(function: try #require(library.makeFunction(name: kernel.entry)))
  let x = (0..<1000).map(Float.init)
  let input = try #require(device.makeBuffer(bytes: x, length: 4000, options: .storageModeShared))
  let output = try #require(device.makeBuffer(length: 4000, options: .storageModeShared))
  var sizes: [UInt32] = [4000, 4000]
  let queue = try #require(device.makeCommandQueue())
  let cb = try #require(queue.makeCommandBuffer()), enc = try #require(cb.makeComputeCommandEncoder())
  enc.setComputePipelineState(pipeline)
  enc.setBuffer(input, offset: 0, index: 0)
  enc.setBuffer(output, offset: 0, index: 1)
  enc.setBytes(&sizes, length: 8, index: 2)
  let group = kernel.workgroup.width
  enc.dispatchThreadgroups(MTLSize(width: (1000 + group - 1) / group, height: 1, depth: 1), threadsPerThreadgroup: kernel.workgroup)
  enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  let got = output.contents().bindMemory(to: Float.self, capacity: 1000)
  #expect((0..<1000).allSatisfy { got[$0] == 2 * x[$0] })
}

@Test func badWGSLThrowsWithMessage() {
  #expect { try Naga.translate("fn main( {", buffers: 1) } throws: { error in
    (error as? NagaError)?.message.contains("expected") == true
  }
}

@Test func onlyBuffersAreBoundsChecked() throws {
  // naga's loop guards and checks on arrays inside a shader made the matmul kernels up to 7x slower
  let source = try Naga.translate("""
    @group(0) @binding(0) var<storage, read_write> out: array<f32>;
    var<workgroup> part: array<f32, 64>;
    @compute @workgroup_size(64) fn main(@builtin(local_invocation_index) i: u32) {
      for (var k = 0u; k < 4u; k++) { part[i] += 1.0; }
      out[i] = part[i];
    }
    """, buffers: 1).source
  #expect(!source.contains("loop_bound"))
  #expect(!source.contains("< 64"), "\(source)")
  #expect(source.contains("if (uint(i) < 1 + (_buffer_sizes"), "\(source)")
}
