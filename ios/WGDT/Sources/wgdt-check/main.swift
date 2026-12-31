// wgdt-check family <fixtures/ir/name> [--matmul tiled|reg8]: every node on this Mac's GPU against M3, mismatches as
// JSON lines; exits 1 if any.
import Foundation
import WGDTCore

let args = CommandLine.arguments
if args.count == 4, args[1] == "msl" { // wgdt-check msl <kernel.wgsl> <buffers>: naga's Metal source (debugging)
  do {
    let k = try Naga.translate(String(contentsOfFile: args[2], encoding: .utf8), buffers: Int(args[3])!)
    print(k.source)
    print("// entry \(k.entry), workgroup \(k.workgroup), sizes \(k.sizes)")
    exit(0)
  } catch { print(error); exit(1) }
}
guard args.count >= 3, args[1] == "family" else {
  FileHandle.standardError.write(Data("usage: wgdt-check family <fixtures/ir/name> [--matmul tiled|reg8]\n".utf8))
  exit(2)
}
let dir = URL(fileURLWithPath: args[2]).standardizedFileURL
let matmul = args.firstIndex(of: "--matmul").map { args[$0 + 1] } ?? "tiled"
let device = dir.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("device")
do {
  let (count, mismatches) = try checkFamily(fixtureDir: dir, kernels: JSKernels(source: .directory(device)), gpu: GPU(), matmul: matmul)
  for m in mismatches { print(String(decoding: try JSONEncoder().encode(m), as: UTF8.self)) }
  FileHandle.standardError.write(Data("\(count) nodes, \(mismatches.count) mismatches\n".utf8))
  exit(mismatches.isEmpty ? 0 : 1)
} catch {
  FileHandle.standardError.write(Data("\(error)\n".utf8))
  exit(2)
}
