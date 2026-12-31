import Foundation
import JavaScriptCore

/// Where the device JavaScript comes from: the repo's device/ folder (tests), or files fetched from the host
/// (HostConnection.fetchModules), keyed by their path from device/ ("../ios/shaders/matmul.metal" for the shaders).
public enum ModuleSource: Sendable {
  case directory(URL)
  case files([String: String])

  /// prepare.js and every module it imports, and the tensor-op shaders, each read with `get` (a path the host serves:
  /// device/<module>, ios/shaders/matmul.metal).
  public static func fetch(_ get: (String) async throws -> String) async throws -> ModuleSource {
    var files: [String: String] = [:], queue = ["prepare.js"]
    while let path = queue.popLast() {
      if files[path] != nil { continue }
      let src = try await get("device/\(path)")
      files[path] = src
      queue += ModuleFlattener.imports(of: src, from: path)
    }
    files["../ios/shaders/matmul.metal"] = try await get("ios/shaders/matmul.metal")
    return .files(files)
  }
}

public struct JSError: Error, CustomStringConvertible {
  public let message: String
  public var description: String { message }
}

/// Any JSON value (the lowered nodes' args are free-form).
public enum JSONValue: Decodable, Equatable, Sendable {
  case null, bool(Bool), number(Double), string(String), array([JSONValue]), object([String: JSONValue])
  public init(from decoder: Decoder) throws {
    let c = try decoder.singleValueContainer()
    if c.decodeNil() { self = .null }
    else if let b = try? c.decode(Bool.self) { self = .bool(b) }
    else if let n = try? c.decode(Double.self) { self = .number(n) }
    else if let s = try? c.decode(String.self) { self = .string(s) }
    else if let a = try? c.decode([JSONValue].self) { self = .array(a) }
    else { self = .object(try c.decode([String: JSONValue].self)) }
  }
}

extension JSONValue: Encodable, ExpressibleByStringLiteral, ExpressibleByIntegerLiteral, ExpressibleByFloatLiteral,
  ExpressibleByBooleanLiteral, ExpressibleByArrayLiteral, ExpressibleByDictionaryLiteral {
  public init(stringLiteral v: String) { self = .string(v) }
  public init(integerLiteral v: Int) { self = .number(Double(v)) }
  public init(floatLiteral v: Double) { self = .number(v) }
  public init(booleanLiteral v: Bool) { self = .bool(v) }
  // no nil literal: `empty ? nil : value` would then mean .null, not "no value"
  public init(arrayLiteral e: JSONValue...) { self = .array(e) }
  public init(dictionaryLiteral e: (String, JSONValue)...) { self = .object(Dictionary(e, uniquingKeysWith: { _, b in b })) }
  public func encode(to encoder: Encoder) throws {
    var c = encoder.singleValueContainer()
    switch self {
    case .null: try c.encodeNil()
    case .bool(let b): try c.encode(b)
    case .number(let n) where !n.isFinite: try c.encodeNil() // as JSON.stringify writes NaN and Infinity
    case .number(let n): if let i = Int(exactly: n) { try c.encode(i) } else { try c.encode(n) }
    case .string(let s): try c.encode(s)
    case .array(let a): try c.encode(a)
    case .object(let o): try c.encode(o)
    }
  }
  /// The value as one line of JSON (a WebSocket message).
  public var jsonText: String { String(decoding: (try? JSONEncoder().encode(self)) ?? Data("null".utf8), as: UTF8.self) }
}

extension JSONValue {
  public var double: Double? { if case .number(let n) = self { n } else { nil } }
  public var array: [JSONValue]? { if case .array(let a) = self { a } else { nil } }
  public subscript(key: String) -> JSONValue? { if case .object(let o) = self { o[key] } else { nil } }
  public subscript(index: Int) -> JSONValue? { if case .array(let a) = self, a.indices.contains(index) { a[index] } else { nil } }
  public var string: String? { if case .string(let s) = self { s } else { nil } }
  public var bool: Bool? { if case .bool(let b) = self { b } else { nil } }
  public var int: Int? { if case .number(let n) = self { Int(exactly: n) } else { nil } }
}

/// A JSON array of two values of different types, as prepareGraph writes a Map's entries.
public struct Pair<A: Decodable & Sendable, B: Decodable & Sendable>: Decodable, Sendable {
  public let first: A, second: B
  public init(from decoder: Decoder) throws {
    var c = try decoder.unkeyedContainer()
    first = try c.decode(A.self)
    second = try c.decode(B.self)
  }
}

public struct Meta: Decodable, Equatable, Sendable {
  public let dtype: String
  public let shape: [Int]
}

/// device/prepare.js prepareGraph's result: see its doc comment.
public struct PreparedGraph: Decodable, Sendable {
  public struct Part: Decodable, Sendable {
    public let node, op, code, out: String
    public let refs: [String]
    public let numel: Int
    public let workgroups: [Int]
    public let scratch: Meta?
    public let matmul: String?
  }
  public struct Plan: Decodable, Sendable {
    public let slotBytes: [Int]
    public let slotOf: [Pair<String, Int>]
  }
  public let nodes: [JSONValue]
  public let metas: [String: Meta]
  public let parts: [Part]
  public let pinned: [String]
  public let viewOf: [Pair<String, String>]
  public let plan: Plan
  public let matmulNodes: [String]
}

public struct GeneratedNodes: Decodable, Sendable {
  public struct Node: Decodable, Sendable {
    public let name, op: String
    public let outs: [String?]?
    public let parts: [PreparedGraph.Part]?
    public let error: String?
  }
  public let metas: [String: Meta]
  public let nodes: [Node]
}

/// The browser's load-time JavaScript (device/prepare.js and what it imports), run in JavaScriptCore.
/// Used by one task at a time (the agent's messages are handled in order).
public final class JSKernels: @unchecked Sendable {
  private let context: JSContext

  public init(source: ModuleSource) throws {
    let script = try ModuleFlattener.flatten(entry: "prepare.js") { path in
      switch source {
      case .directory(let root): return try String(contentsOf: root.appendingPathComponent(path), encoding: .utf8)
      case .files(let files):
        guard let text = files[path] else { throw JSError(message: "\(path): not fetched from the host") }
        return text
      }
    }
    // pools here and in run: without them a finished engine (1.6 MB) lives until its task next suspends
    context = autoreleasepool { JSContext()! }
    // prepare.js reaches no browser API; performance.now stands in for any timing a future file adds
    _ = autoreleasepool { context.evaluateScript("globalThis.performance = { now: () => Date.now() };") }
    try run(script)
  }

  /// prepareGraph(ir, { matmul }) as JSON.stringify writes it (what the tests compare with node's output).
  func prepareJSON(irJSON: Data, matmul: String) throws -> String {
    context.setObject(String(decoding: irJSON, as: UTF8.self), forKeyedSubscript: "__ir" as NSString)
    context.setObject(matmul, forKeyedSubscript: "__matmul" as NSString)
    defer { context.evaluateScript("delete globalThis.__ir; delete globalThis.__matmul;") }
    return try run("JSON.stringify(__modules['prepare.js'].prepareGraph(JSON.parse(__ir), { matmul: __matmul }))").toString()
  }

  public func prepare(irJSON: Data, matmul: String) throws -> PreparedGraph {
    try JSONDecoder().decode(PreparedGraph.self, from: Data(prepareJSON(irJSON: irJSON, matmul: matmul).utf8))
  }

  /// Every node of the graph generated on its own, unlowered (the node checks): one call for the whole graph.
  func generateNodes(irJSON: Data, matmul: String) throws -> GeneratedNodes {
    context.setObject(String(decoding: irJSON, as: UTF8.self), forKeyedSubscript: "__ir" as NSString)
    context.setObject(matmul, forKeyedSubscript: "__matmul" as NSString)
    defer { context.evaluateScript("delete globalThis.__ir; delete globalThis.__matmul;") }
    let json = try run("""
      (() => {
        const ir = JSON.parse(__ir), { generateNode } = __modules['gpu.js'], { matmulCodes } = __modules['autotune.js'];
        const metas = {};
        for (const i of ir.inputs) metas[i.name] = { dtype: i.dtype, shape: i.shape };
        for (const n of ir.nodes) {
          if (n.outs) for (const o of n.outs) { if (o) metas[o.name] = { dtype: o.dtype, shape: o.shape }; }
          else metas[n.name] = n.out;
        }
        const metaOf = (r) => metas[r];
        const nodes = ir.nodes.map((n) => {
          const outs = n.outs ? n.outs.map((o) => (o ? o.name : null)) : null;
          try {
            const run = matmulCodes(n, metaOf) ? { ...n, matmul: __matmul } : n;
            const parts = generateNode(run, metaOf).map((p) => ({ node: n.name, op: n.op, code: p.code, refs: p.refs, out: p.out,
              numel: p.numel, workgroups: p.workgroups, ...(p.scratch && { scratch: p.scratch }) }));
            return { name: n.name, op: n.op, outs, parts };
          } catch (e) { return { name: n.name, op: n.op, outs, error: String(e.message).split('\\n')[0] }; }
        });
        return JSON.stringify({ metas, nodes });
      })()
      """).toString()!
    return try JSONDecoder().decode(GeneratedNodes.self, from: Data(json.utf8))
  }

  /// A function of one of the device modules, called with a JSON array of arguments; its result as JSON.
  func call(_ module: String, _ fn: String, _ argsJSON: String) throws -> String {
    try run("JSON.stringify(__modules['\(module)'].\(fn)(...\(argsJSON)))").toString()
  }

  @discardableResult
  private func run(_ script: String) throws -> JSValue {
    try autoreleasepool {
      context.exception = nil
      let value = context.evaluateScript(script)
      if let e = context.exception {
        throw JSError(message: e.objectForKeyedSubscript("message")?.toString().flatMap { $0 == "undefined" ? nil : $0 } ?? e.toString())
      }
      return value!
    }
  }
}

/// JavaScriptCore has no public ES module loader, so the device's modules become one script: each module a function
/// scope in dependency order, its imports read from the modules before it. Only the forms the device code uses:
/// `import { a, b as c } from './x.js';` and `export function|async function|const|let|class name`.
enum ModuleFlattener {
  private static let importPattern = try! NSRegularExpression(pattern: #"^import\s*\{([^}]*)\}\s*from\s*'([^']+)'\s*;"#,
                                                               options: [.anchorsMatchLines])
  private static let exportPattern = try! NSRegularExpression(
    pattern: #"^export\s+((?:async\s+)?function\*?|const|let|class)\s+([A-Za-z_$][\w$]*)"#, options: [.anchorsMatchLines])
  private static let leftover = try! NSRegularExpression(pattern: #"^(import|export)\b"#, options: [.anchorsMatchLines])

  /// The device-folder paths a module imports.
  static func imports(of src: String, from path: String) -> [String] {
    let ns = src as NSString
    return importPattern.matches(in: src, range: NSRange(location: 0, length: ns.length)).map { resolve(ns.substring(with: $0.range(at: 2)), from: path) }
  }

  static func flatten(entry: String, read: (String) throws -> String) throws -> String {
    var done = Set<String>(), out = ["var __modules = {};"]
    func visit(_ path: String) throws {
      if done.contains(path) { return }
      done.insert(path)
      var src = try read(path)
      let ns = src as NSString
      var replacements: [(NSRange, String)] = []
      for m in importPattern.matches(in: src, range: NSRange(location: 0, length: ns.length)) {
        let dep = resolve(ns.substring(with: m.range(at: 2)), from: path)
        try visit(dep)
        let names = ns.substring(with: m.range(at: 1)).replacingOccurrences(of: " as ", with: ": ")
        replacements.append((m.range, "const {\(names)} = __modules['\(dep)'];"))
      }
      var exports: [String] = []
      for m in exportPattern.matches(in: src, range: NSRange(location: 0, length: ns.length)) {
        exports.append(ns.substring(with: m.range(at: 2)))
        replacements.append((m.range, "\(ns.substring(with: m.range(at: 1))) \(ns.substring(with: m.range(at: 2)))"))
      }
      for (range, text) in replacements.sorted(by: { $0.0.location > $1.0.location }) {
        src = (src as NSString).replacingCharacters(in: range, with: text)
      }
      if let m = leftover.firstMatch(in: src, range: NSRange(location: 0, length: (src as NSString).length)) {
        let line = (src as NSString).substring(with: (src as NSString).lineRange(for: m.range))
        throw JSError(message: "\(path): module syntax the app can't flatten: \(line.trimmingCharacters(in: .whitespacesAndNewlines))")
      }
      out.append("__modules['\(path)'] = (function () {\n'use strict';\n\(src)\nreturn { \(exports.joined(separator: ", ")) };\n})();")
    }
    try visit(entry)
    return out.joined(separator: "\n")
  }

  /// './x.js' or '../x.js' relative to `from`'s folder, as a path from the device folder ('kernels/wgsl.js').
  static func resolve(_ spec: String, from: String) -> String {
    var parts = from.split(separator: "/").map(String.init).dropLast()
    for p in spec.split(separator: "/").map(String.init) {
      if p == ".." { parts = parts.dropLast() } else if p != "." { parts.append(p) }
    }
    return parts.joined(separator: "/")
  }
}
