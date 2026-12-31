import Foundation
import Metal
#if os(iOS)
import os
#endif

/// The hello this app sends (spec/protocol.md, hello; device/agent/worker.js report()).
public enum Hello {
  public static func make(deviceId: String, name: String, device: MTLDevice, matmulInputs: MatmulInputs, cacheBytes: Int,
                          version: String) -> JSONValue {
    let info = ProcessInfo.processInfo
    #if os(iOS)
    let platform = "iOS"
    #else
    let platform = "macOS"
    #endif
    let maxBuffer = JSONValue.number(Double(device.maxBufferLength)) // Metal binds any buffer whole
    return ["type": "hello", "role": "device", "protocol": 6, "device_id": .string(deviceId), "name": .string(name),
            "cache_bytes": .number(Double(cacheBytes)),
            "gpu": ["vendor": "apple", "architecture": .string(device.architecture.name), "description": .string(device.name),
                    "is_fallback": false],
            "limits": ["max_buffer_size": maxBuffer, "max_storage_buffer_binding_size": maxBuffer],
            "machine": ["platform": .string(platform), "cores": .number(Double(info.activeProcessorCount)),
                        "memory_gb": .number(Double(info.physicalMemory >> 30)), "user_agent": .string("wgdt-ios/\(version)")],
            "matmul_inputs": .string(matmulInputs.rawValue), "refusal": .null]
  }

  /// hello.cache_bytes: weights kept between jobs (agent.js cacheBudget's heap / 4).
  public static func cacheBytes() -> Int {
    #if os(iOS)
    Int(os_proc_available_memory()) / 4
    #else
    Int(ProcessInfo.processInfo.physicalMemory / 8)
    #endif
  }

  /// This install's device_id, made once and kept.
  public static func deviceId(_ defaults: UserDefaults = .standard) -> String {
    if let id = defaults.string(forKey: "wgdt.device_id") { return id }
    let id = UUID().uuidString.lowercased()
    defaults.set(id, forKey: "wgdt.device_id")
    return id
  }

  public static var version: String { Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "0" }
}
