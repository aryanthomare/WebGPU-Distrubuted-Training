// wgdt-join <join url> [--float32] [--name <name>] [--test]: the app's device agent as a headless macOS client (M12),
// for checking it on the Mac against a real host. Matmul inputs are bfloat16 unless --float32. --test: Test mode instead,
// jobs queued on the host for "device": "wgdt-ios" (TestJobs.swift).
import Foundation
import WGDTCore

let args = Array(CommandLine.arguments.dropFirst())
guard let joinText = args.first(where: { $0.hasPrefix("http") }), let joinURL = URL(string: joinText) else {
  print("usage: wgdt-join <join url> [--float32] [--name <name>] [--test]")
  exit(2)
}
let inputs: MatmulInputs = args.contains("--float32") ? .float32 : .bfloat16
let name = args.firstIndex(of: "--name").map { args[$0 + 1] } ?? "Mac (wgdt-join)"
let log: @Sendable (String) -> Void = { line in
  print("\(ISO8601DateFormatter().string(from: Date())) \(line)")
  fflush(stdout)
}

let host = HostConnection(joinURL: joinURL, pins: PinStore(), userAgent: "wgdt-ios/\(Hello.version)")
let gpu = try GPU()
if args.contains("--test") {
  log("test mode: jobs queued on \(host.base) for \"device\": \"wgdt-ios\"")
  await TestAgent(host: host, gpu: gpu, log: log).run()
  exit(0)
}
let modules: ModuleSource
do { modules = try await host.fetchModules() } catch {
  log("can't load the device code from \(host.base): \(error)")
  exit(1)
}
let kernels = try JSKernels(source: modules)
let shaders = try ShaderSource.load(from: modules)
let cacheDir = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("wgdt-join")
try? FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
let cacheBytes = Hello.cacheBytes()
let deviceId = Hello.deviceId(UserDefaults(suiteName: "wgdt-join") ?? .standard)
let outbox = Outbox()
let agent = Agent(
  send: { outbox.send($0) },
  getObject: { try await host.getObject($0) },
  upload: { try await host.upload(round: $0, bytes: $1, contentType: $2) },
  loadRuntime: { ir in
    let r = try await Runtime.load(ir: ir, kernels: kernels, gpu: gpu,
                                   options: RuntimeOptions(matmul: "auto", matmulInputs: inputs, cacheDir: cacheDir, tensorShaders: shaders))
    log("graph loaded: matmul \(r.matmulChoice?.kernel ?? "-"), inputs \(r.matmulInputs.rawValue)")
    return r
  },
  status: { log($0.jsonText) },
  cacheBytes: cacheBytes)
let client = DeviceClient(
  agent: agent,
  hello: { Hello.make(deviceId: deviceId, name: name, device: gpu.device, matmulInputs: inputs, cacheBytes: cacheBytes, version: Hello.version) },
  outbox: outbox,
  connect: { try await host.connect() },
  onWelcome: { host.token = $0["session_token"]?.string },
  log: log)
log("joining \(host.base) as \(name) (\(inputs.rawValue) matmul inputs)")
await client.run()
