import Foundation
import Testing
@testable import WGDTCore

/// Review Focus 1: the host's self-signed certificate is trusted on a private address only, pinned on first use,
/// and a different one later is refused, naming both fingerprints, until forgotten.
@Test func pinning() throws {
  let store = PinStore(defaults: UserDefaults(suiteName: "wgdt-pins-\(UUID())")!)
  #expect(throws: PinError.publicHost("8.8.8.8")) { try PinPolicy.check(host: "8.8.8.8", fingerprint: "aa", store: store) }
  #expect(throws: PinError.publicHost("example.com")) { try PinPolicy.check(host: "example.com", fingerprint: "aa", store: store) }
  for host in ["10.1.2.3", "172.16.0.9", "172.31.255.1", "192.168.1.20", "169.254.3.4", "localhost", "127.0.0.1", "fd12::1", "::1"] {
    try PinPolicy.check(host: host, fingerprint: "aa", store: store)
    #expect(store.pin(for: host) == "aa", "\(host)")
  }
  #expect(throws: PinError.publicHost("172.32.0.1")) { try PinPolicy.check(host: "172.32.0.1", fingerprint: "aa", store: store) }
  try PinPolicy.check(host: "192.168.1.20", fingerprint: "aa", store: store) // the same certificate again
  #expect(throws: PinError.changed(old: "aa", new: "bb")) { try PinPolicy.check(host: "192.168.1.20", fingerprint: "bb", store: store) }
  #expect("\(PinError.changed(old: "aa", new: "bb"))".contains("aa") && "\(PinError.changed(old: "aa", new: "bb"))".contains("bb"))
  store.forget(host: "192.168.1.20")
  try PinPolicy.check(host: "192.168.1.20", fingerprint: "bb", store: store)
  #expect(store.pin(for: "192.168.1.20") == "bb")
}
