@group(0) @binding(0) var<storage, read> in0: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x + gid.y * 1024u;
  if (i >= 1000u) { return; }
  var nonfinite = vec3u(0x7f800000u, 0xff800000u, 0x7fc00000u); // +inf, -inf, NaN bits (see literal)
  out[i] = (f32(in0[((i / 1u) % 1000u) * 1u])) * (f32(2.0));
}
