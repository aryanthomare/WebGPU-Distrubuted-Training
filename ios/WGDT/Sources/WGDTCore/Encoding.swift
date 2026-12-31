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
    var out: [String: Tensor] = [:]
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
        continue
      }
      out[name] = Tensor(dtype: dtype, shape: shape, data: shuffle == 4 ? unshuffle(raw) : raw)
    }
    return out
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
  /// [2^14, 2^15) (s = 0 when all zero), as 2 byte planes. nil when a value is NaN or infinite, or would be once scaled back.
  public static func float16Change(_ change: [Float], shape: [Int]) -> Tensor? {
    let bits = change.map(\.bitPattern)
    let top = bits.map { $0 & 0x7fffffff }.max() ?? 0
    if top >= 0x7f800000 { return nil }
    var s = 0
    if top != 0 { s = 14 - ((top >> 23) != 0 ? Int(top >> 23) - 127 : (31 - top.leadingZeroBitCount) - 149) }
    let half = bits.map { f16Bits($0, s) }
    // only a maximum in float32's top binade (s = -113) can round up to 2^15 and decode to 2^128
    if s <= -113 && half.contains(where: { ($0 >> 8) & 0x7f >= 0x78 }) { return nil }
    let planes = Data(half.map { UInt8($0 & 0xff) } + half.map { UInt8($0 >> 8) })
    return Tensor(dtype: "float32", shape: shape, data: planes, wire: "float16", scaleExp: s, shuffled: true)
  }

  /// Undo the byte shuffle: 4 planes of n bytes back to n little-endian 4-byte values.
  static func unshuffle(_ planes: Data) -> Data {
    let p = [UInt8](planes), n = p.count / 4
    var out = [UInt8](repeating: 0, count: p.count)
    for k in 0..<4 { for i in 0..<n { out[4 * i + k] = p[k * n + i] } }
    return Data(out)
  }
}
