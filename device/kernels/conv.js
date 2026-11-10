// Convolution and pooling (forward and backward), 2D, NCHW. Direct kernels: one thread per output element.
// Multi-output ops (graph version 2) return one kernel part per non-null output, each with its own output binding.
import { checkKwargs, kernel } from './wgsl.js';

/** int or [a] or [a, b] (or [] → fallback) as [a, b]. */
function pair(v, fallback) {
  if (v === undefined || v === null || (Array.isArray(v) && v.length === 0)) return fallback;
  if (typeof v === 'number') return [v, v];
  return v.length === 1 ? [v[0], v[0]] : v;
}

function need4d(node, meta, what) {
  if (meta.shape.length !== 4) throw new Error(`${node.name} (${node.op}): ${what} must be 4-D (N, C, H, W), got ${JSON.stringify(meta.shape)}`);
}

/** WGSL lines splitting flat index `i` over a 4-D shape into the four named u32 coordinates. */
function split4(shape, [a, b, c, d]) {
  const [, B, C, D] = shape;
  return `  let ${a} = i / ${B * C * D}u;\n  let ${b} = (i / ${C * D}u) % ${B}u;\n  let ${c} = (i / ${D}u) % ${C}u;\n  let ${d} = i % ${D}u;`;
}

const NAN = (v) => `((bitcast<u32>(${v}) & 0x7fffffffu) > 0x7f800000u)`; // NaN test that no fast-math can fold away

// ---- convolution ----

function convParams(node, inMeta, wMeta, at) {
  const [stride, padding, dilation, transposed, , groups] = node.args.slice(at, at + 6);
  if (transposed) throw new Error(`${node.name} (${node.op}): transposed convolution is not supported`);
  const [N, IC, H, W] = inMeta.shape, [OC, ICg, KH, KW] = wMeta.shape;
  const [SH, SW] = pair(stride, [1, 1]), [PH, PW] = pair(padding, [0, 0]), [DH, DW] = pair(dilation, [1, 1]);
  return { N, IC, H, W, OC, ICg, KH, KW, SH, SW, PH, PW, DH, DW, G: groups, OCg: OC / groups };
}

function convolution(node, metaOf) {
  checkKwargs(node);
  const [x, w, bias] = node.args;
  const inMeta = metaOf(x.ref), wMeta = metaOf(w.ref);
  need4d(node, inMeta, 'input');
  const p = convParams(node, inMeta, wMeta, 3);
  const refs = [x.ref, w.ref, ...(bias ? [bias.ref] : [])];
  const body = `${split4(node.out.shape, ['n', 'oc', 'oh', 'ow'])}
  let g = oc / ${p.OCg}u;
  var acc = ${bias ? 'in2[oc]' : 'f32(0.0)'};
  for (var ic = 0u; ic < ${p.ICg}u; ic++) {
    let c = g * ${p.ICg}u + ic;
    for (var kh = 0u; kh < ${p.KH}u; kh++) {
      let ih = i32(oh * ${p.SH}u + kh * ${p.DH}u) - ${p.PH};
      if (ih < 0 || ih >= ${p.H}) { continue; }
      for (var kw = 0u; kw < ${p.KW}u; kw++) {
        let iw = i32(ow * ${p.SW}u + kw * ${p.DW}u) - ${p.PW};
        if (iw < 0 || iw >= ${p.W}) { continue; }
        acc += in0[((n * ${p.IC}u + c) * ${p.H}u + u32(ih)) * ${p.W}u + u32(iw)] * in1[((oc * ${p.ICg}u + ic) * ${p.KH}u + kh) * ${p.KW}u + kw];
      }
    }
  }
  out[i] = acc;`;
  return { code: kernel(refs.map(metaOf), node.out, body), refs, numel: node.out.shape.reduce((a, b) => a * b, 1) };
}

function convolutionBackward(node, metaOf) {
  checkKwargs(node);
  const [go, x, w] = node.args;
  const goMeta = metaOf(go.ref), inMeta = metaOf(x.ref), wMeta = metaOf(w.ref);
  need4d(node, inMeta, 'input');
  const p = convParams(node, inMeta, wMeta, 4);
  const [, , OH, OW] = goMeta.shape;
  const numelOf = (s) => s.reduce((a, b) => a * b, 1);
  const parts = [];
  const add = (k, refs, body) => {
    const out = node.outs[k];
    if (out) parts.push({ code: kernel(refs.map(metaOf), out, body), refs, numel: numelOf(out.shape), out: k });
  };
  // grad input: every output window that read this pixel, through the matching weight
  add(0, [go.ref, w.ref], `${split4(inMeta.shape, ['n', 'c', 'h', 'w'])}
  let g = c / ${p.ICg}u;
  let ic = c % ${p.ICg}u;
  var acc = f32(0.0);
  for (var j = 0u; j < ${p.OCg}u; j++) {
    let oc = g * ${p.OCg}u + j;
    for (var kh = 0u; kh < ${p.KH}u; kh++) {
      let th = i32(h) + ${p.PH} - i32(kh * ${p.DH}u);
      if (th < 0 || th % ${p.SH} != 0 || th / ${p.SH} >= ${OH}) { continue; }
      let oh = u32(th / ${p.SH});
      for (var kw = 0u; kw < ${p.KW}u; kw++) {
        let tw = i32(w) + ${p.PW} - i32(kw * ${p.DW}u);
        if (tw < 0 || tw % ${p.SW} != 0 || tw / ${p.SW} >= ${OW}) { continue; }
        let ow = u32(tw / ${p.SW});
        acc += in0[((n * ${p.OC}u + oc) * ${OH}u + oh) * ${OW}u + ow] * in1[((oc * ${p.ICg}u + ic) * ${p.KH}u + kh) * ${p.KW}u + kw];
      }
    }
  }
  out[i] = acc;`);
  // grad weight: every (sample, output position) that used this weight
  add(1, [go.ref, x.ref], `${split4(wMeta.shape, ['oc', 'ic', 'kh', 'kw'])}
  let c = (oc / ${p.OCg}u) * ${p.ICg}u + ic;
  var acc = f32(0.0);
  for (var n = 0u; n < ${p.N}u; n++) {
    for (var oh = 0u; oh < ${OH}u; oh++) {
      let ih = i32(oh * ${p.SH}u + kh * ${p.DH}u) - ${p.PH};
      if (ih < 0 || ih >= ${p.H}) { continue; }
      for (var ow = 0u; ow < ${OW}u; ow++) {
        let iw = i32(ow * ${p.SW}u + kw * ${p.DW}u) - ${p.PW};
        if (iw < 0 || iw >= ${p.W}) { continue; }
        acc += in0[((n * ${p.OC}u + oc) * ${OH}u + oh) * ${OW}u + ow] * in1[((n * ${p.IC}u + c) * ${p.H}u + u32(ih)) * ${p.W}u + u32(iw)];
      }
    }
  }
  out[i] = acc;`);
  // grad bias: the output gradient summed over samples and positions
  add(2, [go.ref], `  let oc = i;
  var acc = f32(0.0);
  for (var n = 0u; n < ${p.N}u; n++) {
    for (var o = 0u; o < ${OH * OW}u; o++) { acc += in0[(n * ${p.OC}u + oc) * ${OH * OW}u + o]; }
  }
  out[i] = acc;`);
  return parts;
}

// ---- pooling ----

function poolParams(node, meta, kernelArg, strideArg, paddingArg) {
  need4d(node, meta, 'input');
  const [N, C, H, W] = meta.shape;
  const [KH, KW] = pair(kernelArg, null);
  const [SH, SW] = pair(strideArg, [KH, KW]), [PH, PW] = pair(paddingArg, [0, 0]);
  return { N, C, H, W, KH, KW, SH, SW, PH, PW };
}

/** WGSL for the inclusive range of output rows (or cols) whose window covers input coordinate `v`. */
function covering(v, P, K, S, O, lo, hi) {
  return `  let ${lo}t = i32(${v}) + ${P - K + 1};
  let ${lo} = select(0, (${lo}t + ${S - 1}) / ${S}, ${lo}t > 0);
  let ${hi} = min((i32(${v}) + ${P}) / ${S}, ${O - 1});`;
}

function maxPool(node, metaOf) {
  checkKwargs(node);
  const [x, kernelArg, strideArg, paddingArg, dilation, ceilMode] = node.args;
  if (JSON.stringify(pair(dilation, [1, 1])) !== '[1,1]') throw new Error(`${node.name} (${node.op}): dilation is not supported`);
  if (ceilMode) throw new Error(`${node.name} (${node.op}): ceil_mode is not supported`);
  const p = poolParams(node, metaOf(x.ref), kernelArg, strideArg, paddingArg);
  const [, , OH, OW] = node.outs[0]?.shape ?? node.outs[1].shape;
  // torch: start at the window's first in-range pixel; take a value if it is bigger or NaN (so the last NaN wins)
  const scan = `${split4([p.N, p.C, OH, OW], ['n', 'c', 'oh', 'ow'])}
  let h0 = max(i32(oh * ${p.SH}u) - ${p.PH}, 0);
  let w0 = max(i32(ow * ${p.SW}u) - ${p.PW}, 0);
  let h1 = min(i32(oh * ${p.SH}u) - ${p.PH} + ${p.KH}, ${p.H});
  let w1 = min(i32(ow * ${p.SW}u) - ${p.PW} + ${p.KW}, ${p.W});
  let plane = (n * ${p.C}u + c) * ${p.H * p.W}u;
  var ninf = 0xff800000u; // -inf, via a var: WGSL refuses -inf as a constant expression
  var best = bitcast<f32>(ninf);
  var bestNan = false;
  var bi = u32(h0) * ${p.W}u + u32(w0);
  for (var ih = h0; ih < h1; ih++) {
    for (var iw = w0; iw < w1; iw++) {
      let j = u32(ih) * ${p.W}u + u32(iw);
      let v = in0[plane + j];
      if (${NAN('v')} || (!bestNan && v > best)) { best = v; bi = j; bestNan = ${NAN('v')}; }
    }
  }`;
  const parts = [];
  const numelOf = (s) => s.reduce((a, b) => a * b, 1);
  if (node.outs[0]) parts.push({ code: kernel([metaOf(x.ref)], node.outs[0], `${scan}\n  out[i] = in0[plane + bi];`), refs: [x.ref], numel: numelOf(node.outs[0].shape), out: 0 });
  if (node.outs[1]) parts.push({ code: kernel([metaOf(x.ref)], node.outs[1], `${scan}\n  out[i] = i32(bi);`), refs: [x.ref], numel: numelOf(node.outs[1].shape), out: 1 });
  return parts;
}

function maxPoolBackward(node, metaOf) {
  checkKwargs(node);
  const [go, x, kernelArg, strideArg, paddingArg, dilation, ceilMode, indices] = node.args;
  if (JSON.stringify(pair(dilation, [1, 1])) !== '[1,1]') throw new Error(`${node.name} (${node.op}): dilation is not supported`);
  if (ceilMode) throw new Error(`${node.name} (${node.op}): ceil_mode is not supported`);
  const p = poolParams(node, metaOf(x.ref), kernelArg, strideArg, paddingArg);
  const [, , OH, OW] = metaOf(go.ref).shape;
  const refs = [go.ref, indices.ref];
  // every window covering this pixel whose max (index) is this pixel sends its gradient here
  const body = `${split4(node.out.shape, ['n', 'c', 'h', 'w'])}
${covering('h', p.PH, p.KH, p.SH, OH, 'oh0', 'oh1')}
${covering('w', p.PW, p.KW, p.SW, OW, 'ow0', 'ow1')}
  let me = i32(h * ${p.W}u + w);
  let base = (n * ${p.C}u + c) * ${OH * OW}u;
  var acc = f32(0.0);
  for (var oh = oh0; oh <= oh1; oh++) {
    for (var ow = ow0; ow <= ow1; ow++) {
      let o = base + u32(oh) * ${OW}u + u32(ow);
      if (in1[o] == me) { acc += in0[o]; }
    }
  }
  out[i] = acc;`;
  return { code: kernel(refs.map(metaOf), node.out, body), refs, numel: node.out.shape.reduce((a, b) => a * b, 1) };
}

/** WGSL computing `div` (the window's divisor) for output (oh, ow), per torch's avg_pool2d rules (ceil_mode false). */
function divisor(p, countIncludePad) {
  return `  let hs = i32(oh) * ${p.SH} - ${p.PH};
  let ws = i32(ow) * ${p.SW} - ${p.PW};
  let he = min(hs + ${p.KH}, ${p.H + p.PH});
  let we = min(ws + ${p.KW}, ${p.W + p.PW});
  let padded = f32((he - hs) * (we - ws));
  let hs0 = max(hs, 0);
  let ws0 = max(ws, 0);
  let he0 = min(he, ${p.H});
  let we0 = min(we, ${p.W});
  let div = ${countIncludePad ? 'padded' : 'f32((he0 - hs0) * (we0 - ws0))'};`;
}

function avgPoolArgs(node, rest) {
  const [ceilMode, countIncludePad = true, divisorOverride = null] = rest;
  if (ceilMode) throw new Error(`${node.name} (${node.op}): ceil_mode is not supported`);
  if (divisorOverride !== null && divisorOverride !== undefined) throw new Error(`${node.name} (${node.op}): divisor_override is not supported`);
  return countIncludePad;
}

function avgPool(node, metaOf) {
  checkKwargs(node);
  const [x, kernelArg, strideArg, paddingArg, ...rest] = node.args;
  const countIncludePad = avgPoolArgs(node, rest);
  const p = poolParams(node, metaOf(x.ref), kernelArg, strideArg, paddingArg);
  const body = `${split4(node.out.shape, ['n', 'c', 'oh', 'ow'])}
${divisor(p, countIncludePad)}
  let plane = (n * ${p.C}u + c) * ${p.H * p.W}u;
  var acc = f32(0.0);
  for (var ih = hs0; ih < he0; ih++) {
    for (var iw = ws0; iw < we0; iw++) { acc += in0[plane + u32(ih) * ${p.W}u + u32(iw)]; }
  }
  out[i] = acc / div;`;
  return { code: kernel([metaOf(x.ref)], node.out, body), refs: [x.ref], numel: node.out.shape.reduce((a, b) => a * b, 1) };
}

function avgPoolBackward(node, metaOf) {
  checkKwargs(node);
  const [go, x, kernelArg, strideArg, paddingArg, ...rest] = node.args;
  const countIncludePad = avgPoolArgs(node, rest);
  const p = poolParams(node, metaOf(x.ref), kernelArg, strideArg, paddingArg);
  const [, , OH, OW] = metaOf(go.ref).shape;
  const body = `${split4(node.out.shape, ['n', 'c', 'h', 'w'])}
${covering('h', p.PH, p.KH, p.SH, OH, 'oh0', 'oh1')}
${covering('w', p.PW, p.KW, p.SW, OW, 'ow0', 'ow1')}
  let base = (n * ${p.C}u + c) * ${OH * OW}u;
  var acc = f32(0.0);
  for (var ohi = oh0; ohi <= oh1; ohi++) {
    for (var owi = ow0; owi <= ow1; owi++) {
      let oh = u32(ohi);
      let ow = u32(owi);
${divisor(p, countIncludePad).replace(/^ {2}/gm, '      ')}
      acc += in0[base + oh * ${OW}u + ow] / div;
    }
  }
  out[i] = acc;`;
  return { code: kernel([metaOf(go.ref)], node.out, body), refs: [go.ref], numel: node.out.shape.reduce((a, b) => a * b, 1) };
}

export const CONV = {
  'aten.convolution.default': convolution,
  'aten.convolution_backward.default': convolutionBackward,
  'aten.max_pool2d_with_indices.default': maxPool,
  'aten.max_pool2d_with_indices_backward.default': maxPoolBackward,
  'aten.avg_pool2d.default': avgPool,
  'aten.avg_pool2d_backward.default': avgPoolBackward,
};
