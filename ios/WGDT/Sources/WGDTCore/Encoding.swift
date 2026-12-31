import CryptoKit
import Foundation

/// A tensor as spec/encoding.md carries it: `data` holds the wire bytes in element order (int64 as int32, bool as
/// uint32), except a float16 tensor (`wire` "float16"), whose data is its float16 bits, as 2 byte planes when `shuffled`.
public struct Tensor: Sendable {
  public let dtype: String
  public let shape: [Int]
  public var data: Data
  public var wire: String? = nil
  public var scaleExp = 0
  public var shuffled = false

  public var numel: Int { shape.reduce(1, *) }

  public func float16Bits() -> [UInt16] {
    let b = [UInt8](data), n = b.count / 2
    return shuffled ? (0..<n).map { UInt16(b[$0]) | UInt16(b[n + $0]) << 8 }
                    : (0..<n).map { UInt16(b[2 * $0]) | UInt16(b[2 * $0 + 1]) << 8 }
  }

  /// A float32 tensor's values (a float16 one decoded as device/encoding.js float16Values).
  public func float32Values() -> [Float] {
    wire == "float16" ? TensorSet.float16Values(float16Bits(), scaleExp: scaleExp) : data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
  }
  public func int32Values() -> [Int32] { data.withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) } }
}

public struct TensorSetError: Error, CustomStringConvertible {
  public let message: String
  public var description: String { message }
}

public enum TensorSet {
  /// logical dtype -> bytes per element on the wire
  public static let elementBytes = ["float32": 4, "int32": 4, "int64": 4, "bool": 4, "uint8": 1]
  static let wireOf = ["float32": "float32", "int32": "int32", "int64": "int32", "bool": "uint32", "uint8": "uint8"]
  static let align = 256, scaleExpLimit = 255

  /// float16 bits -> float32 value * 2^-scaleExp, exact in a double, rounded once (host/transfer.py f16_values).
  public static func float16Values(_ bits: [UInt16], scaleExp: Int) -> [Float] {
    let scale = pow(2.0, Double(-scaleExp))
    return bits.map { b in
      let exp = Int(b >> 10) & 31, frac = Double(b & 1023)
      let mag = exp != 0 ? (frac + 1024) * pow(2.0, Double(exp - 25)) : frac * pow(2.0, -24)
      return Float((b & 0x8000 != 0 ? -mag : mag) * scale)
    }
  }

  public static func decode(_ bytes: Data) throws -> [String: Tensor] {
    Dictionary(try decodeOrdered(bytes), uniquingKeysWith: { a, _ in a })
  }

  /// The set's tensors in file order (the order encode writes them back in).
  public static func decodeOrdered(_ bytes: Data) throws -> [(String, Tensor)] {
    func fail(_ m: String) -> TensorSetError { TensorSetError(message: m) }
    let b = [UInt8](bytes)
    guard b.count >= 12 else { throw fail("file too short for the magic/version/header_len prefix") }
    let u32 = { (i: Int) in UInt32(b[i]) | UInt32(b[i + 1]) << 8 | UInt32(b[i + 2]) << 16 | UInt32(b[i + 3]) << 24 }
    let magic = String(decoding: b[0..<4], as: UTF8.self)
    guard magic == "WGTS" else { throw fail("bad magic \"\(magic)\", expected \"WGTS\"") }
    let version = u32(4)
    guard version == 1 || version == 2 else { throw fail("unknown version \(version)") }
    let hlen = Int(u32(8))
    guard 12 + hlen <= b.count else { throw fail("header_len runs past the end of the file") }
    guard let header = try? JSONSerialization.jsonObject(with: Data(b[12..<(12 + hlen)])) as? [String: Any],
          let entries = header["tensors"] as? [Any] else { throw fail("header is not valid tensor-set JSON") }
    let dataStart = (12 + hlen + align - 1) / align * align
    var out: [String: Tensor] = [:], order: [String] = []
    for entry in entries {
      guard let e = entry as? [String: Any] else { throw fail("header entry is not an object") }
      guard let name = e["name"] as? String else { throw fail("tensor name is not a string") }
      guard let dims = e["shape"] as? [NSNumber], dims.allSatisfy({ !CFNumberIsFloatType($0) && $0.intValue >= 0 }) else {
        throw fail("tensor \"\(name)\": shape must be a list of non-negative integers")
      }
      let shape = dims.map(\.intValue)
      guard out[name] == nil else { throw fail("duplicate tensor name \"\(name)\"") }
      let dtype = e["dtype"] as? String ?? "", wire = e["wire_dtype"] as? String ?? ""
      let f16 = dtype == "float32" && wire == "float16"
      guard let wantWire = wireOf[dtype], wantWire == wire || f16 else { throw fail("tensor \"\(name)\": dtype/wire_dtype pair \(dtype)/\(wire) is not allowed") }
      let numel = shape.reduce(1, *), nbytes = e["nbytes"] as? Int ?? -1, offset = e["offset"] as? Int ?? -1
      guard nbytes == numel * (f16 ? 2 : elementBytes[dtype]!) else { throw fail("tensor \"\(name)\": nbytes \(nbytes) does not match shape") }
      guard offset >= 0, offset % align == 0 else { throw fail("tensor \"\(name)\": offset \(offset) is not a multiple of \(align)") }
      let start = dataStart + offset
      guard start + nbytes <= b.count else { throw fail("tensor \"\(name)\": data runs past the end of the file") }
      let shuffle = e["shuffle"] as? Int
      if e["shuffle"] != nil, shuffle != (wire == "float32" ? 4 : wire == "float16" ? 2 : -1) {
        throw fail("tensor \"\(name)\": shuffle is not allowed (4 on float32, 2 on float16)")
      }
      if f16 && version == 1 { throw fail("tensor \"\(name)\": float16 needs version 2, the file says version 1") }
      if e["scale_exp"] != nil && !f16 { throw fail("tensor \"\(name)\": scale_exp is allowed on float16 tensors only") }
      let raw = Data(b[start..<(start + nbytes)])
      if f16 {
        let scale = e["scale_exp"] == nil ? 0 : (e["scale_exp"] as? Int ?? Int.max)
        guard abs(scale) <= scaleExpLimit else { throw fail("tensor \"\(name)\": scale_exp must be an integer in [-255, 255]") }
        let t = Tensor(dtype: dtype, shape: shape, data: raw, wire: "float16", scaleExp: scale, shuffled: shuffle == 2)
        let top = t.float16Bits().map { $0 & 0x7fff }.max() ?? 0
        if top >= 0x7c00 { throw fail("tensor \"\(name)\": bad float16 data: float16 infinity or NaN") }
        if top != 0 && float16Values([top], scaleExp: scale)[0].isInfinite {
          throw fail("tensor \"\(name)\": bad float16 data: float16 value * 2^\(-scale) is beyond float32's range")
        }
        out[name] = t
        order.append(name)
        continue
      }
      out[name] = Tensor(dtype: dtype, shape: shape, data: shuffle == 4 ? unshuffle(raw) : raw)
      order.append(name)
    }
    return order.map { ($0, out[$0]!) }
  }

  /// JSON.stringify's string escaping, then every non-ASCII UTF-16 unit as \uXXXX (Python's json.dumps output).
  static func jsonString(_ s: String) -> String {
    var out = "\""
    for u in s.utf16 {
      switch u {
      case 0x22: out += "\\\""
      case 0x5c: out += "\\\\"
      case 0x08: out += "\\b"
      case 0x0c: out += "\\f"
      case 0x0a: out += "\\n"
      case 0x0d: out += "\\r"
      case 0x09: out += "\\t"
      case 0x20..<0x80: out.unicodeScalars.append(Unicode.Scalar(UInt8(u)))
      default: out += String(format: "\\u%04x", u)
      }
    }
    return out + "\""
  }

  /// device/encoding.js encodeTensorSet: the tensors in the order given, header JSON with sorted keys and no
  /// whitespace, each tensor's data at the next 256-byte boundary; version 2 if any tensor is float16 (whose
  /// scale_exp is always written, with "shuffle": 2 when its data is planes), else version 1.
  public static func encode(_ tensors: [(String, Tensor)]) -> Data {
    var entries: [String] = [], offset = 0, anyF16 = false
    for (name, t) in tensors {
      let f16 = t.wire == "float16"
      anyF16 = anyF16 || f16
      var e = "{\"dtype\":\(jsonString(t.dtype)),\"name\":\(jsonString(name)),\"nbytes\":\(t.data.count),\"offset\":\(offset),"
      if f16 { e += "\"scale_exp\":\(t.scaleExp)," }
      e += "\"shape\":[\(t.shape.map(String.init).joined(separator: ","))],"
      if f16 && t.shuffled { e += "\"shuffle\":2," }
      e += "\"wire_dtype\":\(jsonString(f16 ? "float16" : wireOf[t.dtype] ?? t.dtype))}"
      entries.append(e)
      offset = (offset + t.data.count + align - 1) / align * align
    }
    let header = Data("{\"tensors\":[\(entries.joined(separator: ","))]}".utf8)
    let dataStart = (12 + header.count + align - 1) / align * align
    var out = Data("WGTS".utf8)
    for v in [UInt32(anyF16 ? 2 : 1), UInt32(header.count)] { withUnsafeBytes(of: v.littleEndian) { out.append(contentsOf: $0) } }
    out.append(header)
    for (_, t) in tensors {
      out.append(Data(count: dataStart + (out.count - dataStart + align - 1) / align * align - out.count))
      out.append(t.data)
    }
    if tensors.isEmpty { out.append(Data(count: dataStart - out.count)) }
    return out
  }

  /// A change set (host/encoding.py encode_change): each (name, change values, shape) as float16 with its own
  /// scale_exp, as 2 byte planes with `shuffle`. A NaN or infinite change throws RuntimeError.nonFinite.
  public static func encodeChange(_ changes: [(String, [Float], [Int])], shuffle: Bool) throws -> Data {
    encode(try changes.map { name, values, shape in
      guard let t = float16Change(values, shape: shape, planes: shuffle) else { throw RuntimeError.nonFinite("non-finite change in \(name)") }
      return (name, t)
    })
  }

  /// The bytes as one gzip member (RFC 1952), as CompressionStream("gzip") writes: a change upload when the job asks.
  public static func gzip(_ data: Data) throws -> Data {
    let deflated = data.isEmpty ? Data([0x03, 0x00]) : try (data as NSData).compressed(using: .zlib) as Data // raw DEFLATE
    var out = Data([0x1f, 0x8b, 0x08, 0, 0, 0, 0, 0, 0, 0xff])
    out.append(deflated)
    for v in [crc32(data), UInt32(truncatingIfNeeded: data.count)] { withUnsafeBytes(of: v.littleEndian) { out.append(contentsOf: $0) } }
    return out
  }

  private static let crcTable: [UInt32] = (0..<256).map { n in
    (0..<8).reduce(UInt32(n)) { c, _ in c & 1 != 0 ? 0xedb88320 ^ (c >> 1) : c >> 1 }
  }

  static func crc32(_ data: Data) -> UInt32 {
    ~data.reduce(~UInt32(0)) { crcTable[Int(($0 ^ UInt32($1)) & 0xff)] ^ ($0 >> 8) }
  }

  /// Content ID: lowercase hex SHA-256 of the bytes (spec/protocol.md).
  public static func contentId(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
  }

  /// host/transfer.py f16_bits for one float32 value given as its bits, scaled by 2^s: round to nearest, ties to
  /// even; 0x7C00 above float16's range (device/transfer.js f16Bits).
  static func f16Bits(_ u: UInt32, _ s: Int) -> UInt16 {
    let sign = (u >> 16) & 0x8000, ef = (u >> 23) & 0xff
    var m = u & 0x7fffff
    if ef != 0 { m |= 0x800000 }
    if m == 0 { return UInt16(sign) }
    let e = Int(max(ef, 1)) - 150 + s
    let q = max((31 - m.leadingZeroBitCount) + e - 10, -24), shift = q - e
    var r: UInt32 = 0
    if shift <= 0 { r = m << UInt32(-shift) } else if shift < 25 {
      let kept = m >> UInt32(shift), rem = m & ((1 << UInt32(shift)) - 1), half: UInt32 = 1 << UInt32(shift - 1)
      r = kept + (rem > half || (rem == half && kept & 1 == 1) ? 1 : 0)
    }
    return UInt16(sign | min(UInt32(q + 24) * 1024 + r, 0x7c00))
  }

  /// A change as a float16 upload (device/transfer.js encodeChanges): scaled by 2^s so its largest |value| is in
  /// [2^14, 2^15) (s = 0 when all zero), as 2 byte planes (`planes`) or in element order. nil when a value is NaN or infinite, or would be once scaled back.
  public static func float16Change(_ change: [Float], shape: [Int], planes: Bool = true) -> Tensor? {
    let bits = change.map(\.bitPattern)
    let top = bits.map { $0 & 0x7fffffff }.max() ?? 0
    if top >= 0x7f800000 { return nil }
    var s = 0
    if top != 0 { s = 14 - ((top >> 23) != 0 ? Int(top >> 23) - 127 : (31 - top.leadingZeroBitCount) - 149) }
    let half = bits.map { f16Bits($0, s) }
    // only a maximum in float32's top binade (s = -113) can round up to 2^15 and decode to 2^128
    if s <= -113 && half.contains(where: { ($0 >> 8) & 0x7f >= 0x78 }) { return nil }
    let data = planes ? Data(half.map { UInt8($0 & 0xff) } + half.map { UInt8($0 >> 8) })
                      : Data(half.flatMap { [UInt8($0 & 0xff), UInt8($0 >> 8)] })
    return Tensor(dtype: "float32", shape: shape, data: data, wire: "float16", scaleExp: s, shuffled: planes)
  }

  /// Undo the byte shuffle: 4 planes of n bytes back to n little-endian 4-byte values.
  static func unshuffle(_ planes: Data) -> Data {
    let p = [UInt8](planes), n = p.count / 4
    var out = [UInt8](repeating: 0, count: p.count)
    for k in 0..<4 { for i in 0..<n { out[4 * i + k] = p[k * n + i] } }
    return Data(out)
  }
}
