import CryptoKit
import Foundation
import Network

/// Why the host's certificate was not trusted (Review Focus 1).
public enum PinError: Error, Equatable, CustomStringConvertible {
  case publicHost(String), changed(old: String, new: String)
  public var description: String {
    switch self {
    case .publicHost(let h): "\(h) is not a private address: its self-signed certificate is not trusted"
    case .changed(let old, let new):
      "the host's certificate changed: pinned \(old), now \(new). If the host was reinstalled (a new certs/), forget the old one"
    }
  }
}

/// Certificate fingerprints pinned on first use, by host.
public final class PinStore: @unchecked Sendable { // UserDefaults is thread-safe
  let defaults: UserDefaults
  public init(defaults: UserDefaults = .standard) { self.defaults = defaults }
  public func pin(for host: String) -> String? { defaults.string(forKey: "wgdt.pin." + host) }
  func set(_ fingerprint: String, for host: String) { defaults.set(fingerprint, forKey: "wgdt.pin." + host) }
  public func forget(host: String) { defaults.removeObject(forKey: "wgdt.pin." + host) }
}

/// The host serves HTTPS with a self-signed certificate (CLAUDE.md: WebGPU needs a secure context). It is trusted only
/// on a private address, and only the certificate first seen there.
public enum PinPolicy {
  static func isPrivate(_ host: String) -> Bool {
    let h = host.trimmingCharacters(in: CharacterSet(charactersIn: "[]")).lowercased()
    if h == "localhost" { return true }
    if let v4 = IPv4Address(h) {
      let b = [UInt8](v4.rawValue)
      return b[0] == 10 || b[0] == 127 || (b[0] == 172 && (16...31).contains(b[1])) || (b[0] == 192 && b[1] == 168)
        || (b[0] == 169 && b[1] == 254)
    }
    if let v6 = IPv6Address(h) { return v6 == .loopback || ([UInt8](v6.rawValue)[0] & 0xfe) == 0xfc }
    return false
  }

  public static func check(host: String, fingerprint: String, store: PinStore) throws {
    guard isPrivate(host) else { throw PinError.publicHost(host) }
    if let old = store.pin(for: host) {
      if old != fingerprint { throw PinError.changed(old: old, new: fingerprint) }
    } else {
      store.set(fingerprint, for: host)
    }
  }
}

final class PinningDelegate: NSObject, URLSessionDelegate, @unchecked Sendable {
  let pins: PinStore
  private let lock = NSLock()
  private var _lastError: PinError?
  var lastError: PinError? { lock.withLock { _lastError } }
  init(pins: PinStore) { self.pins = pins }

  func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
                  completionHandler: @escaping @Sendable (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
    let space = challenge.protectionSpace
    guard space.authenticationMethod == NSURLAuthenticationMethodServerTrust, let trust = space.serverTrust,
          let leaf = (SecTrustCopyCertificateChain(trust) as? [SecCertificate])?.first else {
      return completionHandler(.performDefaultHandling, nil)
    }
    let fingerprint = SHA256.hash(data: SecCertificateCopyData(leaf) as Data).map { String(format: "%02x", $0) }.joined()
    do {
      try PinPolicy.check(host: space.host, fingerprint: fingerprint, store: pins)
      completionHandler(.useCredential, URLCredential(trust: trust))
    } catch PinError.publicHost {
      completionHandler(.performDefaultHandling, nil) // a public host: only a certificate the system trusts
    } catch {
      lock.withLock { _lastError = error as? PinError }
      completionHandler(.cancelAuthenticationChallenge, nil)
    }
  }
}

/// One WebSocket connection to the host.
public protocol Transport: Sendable {
  func send(_ text: String) async throws
  /// The next message; nil once the connection has closed.
  func receive() async throws -> String?
  /// The close code (4000: the host quit; 4001: replaced by another connection of this device).
  var closeCode: Int { get }
  func close()
}

final class WebSocketTransport: Transport, @unchecked Sendable {
  let task: URLSessionWebSocketTask
  init(_ task: URLSessionWebSocketTask) { self.task = task }
  func send(_ text: String) async throws { try await task.send(.string(text)) }
  func receive() async throws -> String? {
    do {
      switch try await task.receive() {
      case .string(let s): return s
      case .data(let d): return String(decoding: d, as: UTF8.self)
      @unknown default: return nil
      }
    } catch {
      if task.closeCode != .invalid || task.closeReason != nil { return nil }
      throw error
    }
  }
  var closeCode: Int {
    if task.closeCode != .invalid { return task.closeCode.rawValue }
    // URLSessionWebSocketTask.CloseCode has no case for 4000-4999: the host's reasons say which
    switch task.closeReason.map({ String(decoding: $0, as: UTF8.self) }) {
    case "host quit": return 4000
    case "replaced": return 4001
    default: return 1006
    }
  }
  func close() { task.cancel(with: .goingAway, reason: nil) }
}

public struct HostError: Error, CustomStringConvertible {
  public let description: String
}

/// The host's endpoints (spec/protocol.md): the WebSocket, GET /obj/<id>, POST /upload/<round>, and the device files.
public final class HostConnection: TestHost, @unchecked Sendable {
  public let base: URL
  let session: URLSession
  let delegate: PinningDelegate
  let userAgent: String
  private let lock = NSLock()
  private var _token: String?
  /// welcome.session_token: sent with each upload.
  public var token: String? {
    get { lock.withLock { _token } }
    set { lock.withLock { _token = newValue } }
  }

  /// `joinURL`: the URL the host prints (https://<LAN IP>:<port>/).
  public init(joinURL: URL, pins: PinStore, userAgent: String = "wgdt-ios/\(Hello.version)") {
    var c = URLComponents(url: joinURL, resolvingAgainstBaseURL: false)!
    c.path = "/"
    c.query = nil
    base = c.url!
    delegate = PinningDelegate(pins: pins)
    session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)
    self.userAgent = userAgent
  }

  private func request(_ path: String) -> URLRequest {
    var r = URLRequest(url: base.appendingPathComponent(path))
    r.setValue(userAgent, forHTTPHeaderField: "User-Agent")
    return r
  }

  /// A refused certificate surfaces as its PinError, not as a cancelled request.
  private func load(_ r: URLRequest, body: Data? = nil) async throws -> (Data, Int) {
    do {
      let (data, response) = if let body { try await session.upload(for: r, from: body) } else { try await session.data(for: r) }
      return (data, (response as? HTTPURLResponse)?.statusCode ?? 0)
    } catch {
      if let pin = delegate.lastError { throw pin }
      throw error
    }
  }

  public func getObject(_ id: String) async throws -> Data {
    var r = request("obj/\(id)")
    r.setValue("gzip", forHTTPHeaderField: "Accept-Encoding") // URLSession inflates it
    let (data, status) = try await load(r)
    guard status == 200 else { throw HostError(description: "GET /obj/\(id): \(status)") }
    return data
  }

  public func upload(round: Int, bytes: Data, contentType: String?) async throws -> String {
    var r = request("upload/\(round)")
    r.httpMethod = "POST"
    r.setValue(token ?? "", forHTTPHeaderField: "X-Session-Token")
    if let contentType { r.setValue(contentType, forHTTPHeaderField: "Content-Type") }
    let (data, status) = try await load(r, body: bytes)
    guard status == 200, case .string(let id)? = (try? JSONDecoder().decode(JSONValue.self, from: data))?["id"] else {
      throw HostError(description: "upload for round \(round): \(status) \(String(decoding: data.prefix(200), as: UTF8.self))")
    }
    return id
  }

  /// A file the host serves, by its path (fixtures/bench/x.json).
  public func file(_ path: String) async throws -> Data {
    let (data, status) = try await load(request(path))
    guard status == 200 else { throw HostError(description: "GET /\(path): \(status)") }
    return data
  }

  /// The host's device code and shaders: the app runs the host's version of them, so a change needs no reinstall.
  public func fetchModules() async throws -> ModuleSource {
    try await ModuleSource.fetch { String(decoding: try await file($0), as: UTF8.self) }
  }

  /// Test mode's queue (host/coordinator/bench_queue.py): the next job for this user agent, nil when none is queued.
  public func next() async throws -> JSONValue? {
    let (data, status) = try await load(request("bench/next"))
    if status == 204 { return nil }
    guard status == 200 else { throw HostError(description: "GET /bench/next: \(status)") }
    return try JSONDecoder().decode(JSONValue.self, from: data)
  }

  public func post(_ result: JSONValue) async throws {
    var r = request("bench/result")
    r.httpMethod = "POST"
    r.setValue("application/json", forHTTPHeaderField: "Content-Type")
    let (_, status) = try await load(r, body: Data(result.jsonText.utf8))
    guard status == 200 else { throw HostError(description: "POST /bench/result: \(status)") }
  }

  public func modules() async throws -> ModuleSource { try await fetchModules() }

  public func connect() async throws -> Transport {
    var c = URLComponents(url: base.appendingPathComponent("ws"), resolvingAgainstBaseURL: false)!
    c.scheme = "wss"
    var r = URLRequest(url: c.url!)
    r.setValue(userAgent, forHTTPHeaderField: "User-Agent")
    let task = session.webSocketTask(with: r)
    task.maximumMessageSize = 16 << 20
    task.resume()
    return WebSocketTransport(task)
  }
}

/// Messages to the host, in the order sent, over whichever connection is open (none: dropped, as a closed WebSocket
/// drops them in the browser).
public final class Outbox: @unchecked Sendable {
  private let lock = NSLock()
  private var _current: Transport?
  private let continuation: AsyncStream<String>.Continuation
  var current: Transport? {
    get { lock.withLock { _current } }
    set { lock.withLock { _current = newValue } }
  }
  public init() {
    let (stream, c) = AsyncStream<String>.makeStream()
    continuation = c
    Task { [weak self] in for await text in stream { try? await self?.current?.send(text) } }
  }
  public func send(_ msg: JSONValue) { continuation.yield(msg.jsonText) }
}

/// device/agent/worker.js: connect, say hello, hand messages to the agent (prefetch and merge at once, the rest one at a
/// time), and reconnect after a close (every `reconnectDelay`), except when the host quit (4000) or another
/// connection of this device replaced this one (4001). The agent keeps its compiled graph across reconnects.
public actor DeviceClient {
  let agent: Agent
  let hello: @Sendable () -> JSONValue
  let outbox: Outbox?
  let reconnectDelay: Duration
  let connect: @Sendable () async throws -> Transport
  let onWelcome: @Sendable (JSONValue) -> Void
  let log: @Sendable (String) -> Void
  public private(set) var token: String?
  private var chain: Task<Void, Never>?

  public init(agent: Agent, hello: @escaping @Sendable () -> JSONValue, outbox: Outbox? = nil, reconnectDelay: Duration = .seconds(2),
              connect: @escaping @Sendable () async throws -> Transport, onWelcome: @escaping @Sendable (JSONValue) -> Void = { _ in },
              log: @escaping @Sendable (String) -> Void = { _ in }) {
    self.agent = agent
    self.hello = hello
    self.outbox = outbox
    self.reconnectDelay = reconnectDelay
    self.connect = connect
    self.onWelcome = onWelcome
    self.log = log
  }

  /// Returns when the host quit, this device was replaced, or the task (or `connect`) was cancelled.
  public func run() async {
    while !Task.isCancelled {
      let t: Transport
      do { t = try await connect() } catch is CancellationError { return } catch {
        log("can't connect: \(error)")
        try? await Task.sleep(for: reconnectDelay)
        continue
      }
      outbox?.current = t
      do {
        try await t.send(hello().jsonText)
        while let text = try await t.receive() {
          guard let msg = try? JSONDecoder().decode(JSONValue.self, from: Data(text.utf8)) else { continue }
          if msg["type"] == "welcome" {
            token = msg["session_token"]?.string
            onWelcome(msg)
          }
          if await !agent.arrived(msg) {
            let previous = chain
            chain = Task { await previous?.value; await self.agent.handle(msg) }
          }
        }
      } catch {
        log("connection: \(error)")
      }
      outbox?.current = nil
      t.close()
      switch t.closeCode {
      case 4000: log("closed: the host quit"); return
      case 4001: log("closed: this device is connected elsewhere"); return
      default: log("closed (\(t.closeCode)): reconnecting")
      }
      try? await Task.sleep(for: reconnectDelay)
    }
  }
}
