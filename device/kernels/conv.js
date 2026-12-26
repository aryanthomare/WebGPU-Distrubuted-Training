// Convolution and pooling (forward and backward), 2D, NCHW. Pooling and convolutions with few channels: direct kernels, one
// thread per output element. With more channels a convolution is a matrix multiply per group, channels by positions, and
// runs on the matmul kernels (matrix.js `tiles`), whose loads read straight from the image.
// Multi-output ops (graph version 2) return one kernel part per non-null output, each with its own output binding.
import { canTile, tiles } from './matrix.js';
import { sum } from './reduce.js';
import { checkKwargs, isNan, kernel, numel } from './wgsl.js';

/** int or [a] or [a, b] (or [] → fallback) as [a, b]. */
function pair(v, fallback) {
  if (v === undefined || v === null || (Array.isArray(v) && v.length === 0)) return fallback;
  if (typeof v === 'number') return [v, v];
  return v.length === 1 ? [v[0], v[0]] : v;
}

function need4d(node, meta, what) {
  if (meta.shape.length !== 4) throw new Error(`${node.name} (${node.op}): ${what} must be 4-D (N, C, H, W), got ${JSON.stringify(meta.shape)}`);
}

/** WGSL lines splitting a flat index over a 4-D shape into the four named u32 coordinates. */
function split4(shape, [a, b, c, d], i = 'i') {
  const [, B, C, D] = shape;
  return `  let ${a} = ${i} / ${B * C * D}u;\n  let ${b} = (${i} / ${C * D}u) % ${B}u;\n  let ${c} = (${i} / ${D}u) % ${C}u;\n  let ${d} = ${i} % ${D}u;`;
}

// ---- convolution ----

function convParams(node, inMeta, wMeta, at) {
  const [stride, padding, dilation, transposed, , groups] = node.args.slice(at, at + 6);
  if (transposed) throw new Error(`${node.name} (${node.op}): transposed convolution is not supported`);
  const [N, IC, H, W] = inMeta.shape, [OC, ICg, KH, KW] = wMeta.shape;
  const [SH, SW] = pair(stride, [1, 1]), [PH, PW] = pair(padding, [0, 0]), [DH, DW] = pair(dilation, [1, 1]);
  return { N, IC, H, W, OC, ICg, KH, KW, SH, SW, PH, PW, DH, DW, G: groups, OCg: OC / groups };
}

// As tiles: at least `minRows` channels on the output's side and `minKernel` values on the kernel's. Measured on an RTX 5080 and a
// Mac M4 (docs/benchmarks.md): with 8 channels the direct kernels are still faster on both.
const TILES = { minRows: 16, minKernel: 32 };
// A weight gradient has few outputs and a long sum, so it runs as partial sums. As tiles: like SPLIT_K in lower.js. Directly: over
// blocks of the samples' rows, at most `threads` partials in all.
const SPLIT = { minChunk: 128, targetTiles: 256, maxSplit: 64 }, BLOCKS = { minSummed: 256, max: 128, threads: 262144 };

const asTiles = (kernelSide, plan) => plan.M >= TILES.minRows && kernelSide >= TILES.minKernel && canTile(plan);

/** WGSL function: the pixel (sample s, channel c) that kernel value t reads for output position o; 0 in the padding. */
const pixelFn = (p, OW, input) => `fn pixel(s: u32, c: u32, o: u32, t: u32) -> f32 {
  let ih = i32(o / ${OW}u * ${p.SH}u + t / ${p.KW}u * ${p.DH}u) - ${p.PH};
  let iw = i32(o % ${OW}u * ${p.SW}u + t % ${p.KW}u * ${p.DW}u) - ${p.PW};
  if (ih < 0 || ih >= ${p.H} || iw < 0 || iw >= ${p.W}) { return 0.0; }
  return in${input}[((s * ${p.IC}u + c) * ${p.H}u + u32(ih)) * ${p.W}u + u32(iw)];
}`;

function convolution(node, metaOf) {
  checkKwargs(node);
  const [x, w, bias] = node.args;
  const inMeta = metaOf(x.ref), wMeta = metaOf(w.ref);
  need4d(node, inMeta, 'input');
  const p = convParams(node, inMeta, wMeta, 3);
  const refs = [x.ref, w.ref, ...(bias ? [bias.ref] : [])];
  const [, , OH, OW] = node.out.shape, OO = OH * OW, KK = p.KH * p.KW;
  // out[channel, position] = weight[channel, kernel value] @ image[kernel value, position], a kernel value being (input channel, kh, kw)
  const plan = { B: p.G, M: p.OCg, N: p.N * OO, K: p.ICg * KK };
  if (asTiles(plan.K, plan)) {
    return tiles(node, { ...plan, refs, metas: refs.map(metaOf), out: node.out, head: pixelFn(p, OW, 0),
      a: `in1[(q * ${p.OCg}u + m) * ${plan.K}u + k]`,
      b: `pixel(n / ${OO}u, q * ${p.ICg}u + k / ${KK}u, n % ${OO}u, k % ${KK}u)`,
      at: `((n / ${OO}u) * ${p.OC}u + q * ${p.OCg}u + m) * ${OO}u + n % ${OO}u`,
      plus: bias ? `in2[q * ${p.OCg}u + m] + ` : '' });
  }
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
  return { code: kernel(refs.map(metaOf), node.out, body), refs, numel: numel(node.out.shape) };
}

/**
 * The input gradient as tiles: grad[input channel, pixel] = weight[input channel, kernel value] @ out grad[kernel value, pixel].
 * With a stride, only some kernel values reach a given pixel, the same ones for all pixels x = i * S + ph of a phase ph: those k with
 * k * D = ph + P (mod S). So each pair of phases (row, column) is a product of its own, over its own kernel values:
 * with g = gcd(S, D), none unless g divides ph + P, else k = first(ph), first(ph) + S / g, ... Null where the direct kernel is better.
 */
function inputGradTiles(node, metaOf, p, out) {
  const [go, , w] = node.args, [, , OH, OW] = metaOf(go.ref).shape;
  const axis = (S, D, P, K, size) => {
    let g = S;
    for (let r = D % S; r; [g, r] = [r, g % r]); // gcd(S, D)
    const step = S / g;
    let inverse = 0; // of D / g, mod step
    while ((inverse * (D / g)) % step !== 1 % step) inverse++;
    return { taps: Math.ceil(K / step), pixels: Math.ceil(size / S), g,
      tap: (ph, j) => `(${ph} + ${P}u) / ${g}u * ${inverse}u % ${step}u + ${j} * ${step}u` };
  };
  const h = axis(p.SH, p.DH, p.PH, p.KH, p.H), v = axis(p.SW, p.DW, p.PW, p.KW, p.W);
  const phases = p.SH * p.SW, taps = h.taps * v.taps, pixels = h.pixels * v.pixels;
  const plan = { B: p.G * phases, M: p.ICg, N: p.N * pixels, K: p.OCg * taps };
  if (!asTiles(plan.K, plan)) return null;
  const refs = [go.ref, w.ref];
  const head = `const NONE = vec2u(${p.KH}u, ${p.KW}u);
/** (kh, kw) of kernel value j of product q, or a value past the kernel's edge. */
fn tap(q: u32, j: u32) -> vec2u {
  let ph = q % ${phases}u / ${p.SW}u;
  let pw = q % ${p.SW}u;
  if ((ph + ${p.PH}u) % ${h.g}u != 0u || (pw + ${p.PW}u) % ${v.g}u != 0u) { return NONE; }
  return vec2u(${h.tap('ph', `(j / ${v.taps}u)`)}, ${v.tap('pw', `(j % ${v.taps}u)`)});
}
fn weight(q: u32, m: u32, k: u32) -> f32 {
  let t = tap(q, k % ${taps}u);
  if (t.x >= NONE.x || t.y >= NONE.y) { return 0.0; }
  return in1[(((q / ${phases}u * ${p.OCg}u + k / ${taps}u) * ${p.ICg}u + m) * ${p.KH}u + t.x) * ${p.KW}u + t.y];
}
fn grad(q: u32, k: u32, n: u32) -> f32 {
  let t = tap(q, k % ${taps}u);
  if (t.x >= NONE.x || t.y >= NONE.y) { return 0.0; }
  let at = n % ${pixels}u;
  let th = i32(at / ${v.pixels}u * ${p.SH}u + q % ${phases}u / ${p.SW}u + ${p.PH}u) - i32(t.x * ${p.DH}u);
  let tw = i32(at % ${v.pixels}u * ${p.SW}u + q % ${p.SW}u + ${p.PW}u) - i32(t.y * ${p.DW}u);
  if (th < 0 || tw < 0 || th / ${p.SH} >= ${OH} || tw / ${p.SW} >= ${OW}) { return 0.0; }
  return in0[((n / ${pixels}u * ${p.OC}u + q / ${phases}u * ${p.OCg}u + k / ${taps}u) * ${OH}u + u32(th / ${p.SH})) * ${OW}u + u32(tw / ${p.SW})];
}`;
  const row = `(n % ${pixels}u / ${v.pixels}u * ${p.SH}u + q % ${phases}u / ${p.SW}u)`, col = `(n % ${v.pixels}u * ${p.SW}u + q % ${p.SW}u)`;
  return tiles(node, { ...plan, refs, metas: refs.map(metaOf), out, head, a: 'weight(q, m, k)', b: 'grad(q, k, n)',
    at: `((n / ${pixels}u * ${p.IC}u + q / ${phases}u * ${p.ICg}u + m) * ${p.H}u + ${row}) * ${p.W}u + ${col}`,
    fits: p.H % p.SH || p.W % p.SW ? `${row} < ${p.H}u && ${col} < ${p.W}u` : '' });
}

/** The weight gradient's parts: out grad[channel, position] @ image[position, kernel value], or the direct kernel; long sums as partials. */
function weightGrad(node, metaOf, p, out) {
  const [go, x] = node.args, [, , OH, OW] = metaOf(go.ref).shape, refs = [go.ref, x.ref], metas = refs.map(metaOf);
  const OO = OH * OW, KK = p.KH * p.KW, weights = numel(out.shape), values = p.N * OO;
  const partials = (count) => ({ name: `${node.name}#weight`, dtype: out.dtype, shape: [count, weights] });
  const withSum = (part, partial) => [{ ...part, scratch: partial },
    sum({ name: node.name, op: node.op, args: [{ ref: partial.name }, [0]], kwargs: {}, out: { dtype: out.dtype, shape: [weights] } }, () => partial)];

  const plan = { B: p.G, M: p.OCg, N: p.ICg * KK, K: values }, count = p.G * Math.ceil(plan.M / 64) * Math.ceil(plan.N / 64);
  const S = Math.max(1, Math.min(Math.ceil(SPLIT.targetTiles / count), Math.floor(values / SPLIT.minChunk), SPLIT.maxSplit));
  if (asTiles(plan.N, { ...plan, S })) {
    const partial = partials(S), part = tiles(node, { ...plan, S, refs, metas, out: S > 1 ? partial : out, head: pixelFn(p, OW, 1),
      a: `in0[(k / ${OO}u * ${p.OC}u + q * ${p.OCg}u + m) * ${OO}u + k % ${OO}u]`,
      b: `pixel(k / ${OO}u, q * ${p.ICg}u + n / ${KK}u, k % ${OO}u, n % ${KK}u)` });
    return S > 1 ? withSum(part, partial) : [part];
  }

  const rows = p.N * OH, wanted = values < BLOCKS.minSummed ? 1 : Math.max(1, Math.min(BLOCKS.max, Math.floor(BLOCKS.threads / weights)));
  const block = Math.ceil(rows / wanted), blocks = Math.ceil(rows / block), partial = partials(blocks);
  const code = kernel(metas, blocks > 1 ? partial : out, `  let e = i % ${weights}u;
${split4(out.shape, ['oc', 'ic', 'kh', 'kw'], 'e')}
  let first = i / ${weights}u * ${block}u; // rows of the output, over all samples
  let c = (oc / ${p.OCg}u) * ${p.ICg}u + ic;
  var acc = f32(0.0);
  for (var r = first; r < min(first + ${block}u, ${rows}u); r++) {
    let n = r / ${OH}u;
    let oh = r % ${OH}u;
    let ih = i32(oh * ${p.SH}u + kh * ${p.DH}u) - ${p.PH};
    if (ih < 0 || ih >= ${p.H}) { continue; }
    for (var ow = 0u; ow < ${OW}u; ow++) {
      let iw = i32(ow * ${p.SW}u + kw * ${p.DW}u) - ${p.PW};
      if (iw < 0 || iw >= ${p.W}) { continue; }
      acc += in0[((n * ${p.OC}u + oc) * ${OH}u + oh) * ${OW}u + ow] * in1[((n * ${p.IC}u + c) * ${p.H}u + u32(ih)) * ${p.W}u + u32(iw)];
    }
  }
  out[i] = acc;`);
  const part = { code, refs, numel: blocks * weights };
  return blocks > 1 ? withSum(part, partial) : [part];
}

function convolutionBackward(node, metaOf) {
  checkKwargs(node);
  const [go, x, w] = node.args;
  const goMeta = metaOf(go.ref), inMeta = metaOf(x.ref), wMeta = metaOf(w.ref);
  need4d(node, inMeta, 'input');
  const p = convParams(node, inMeta, wMeta, 4);
  const [, , OH, OW] = goMeta.shape;
  const [gradInput, gradWeight, gradBias] = node.outs, parts = [];
  if (gradInput) parts.push({ ...(inputGradTiles(node, metaOf, p, gradInput) ?? direct()), out: 0 });
  if (gradWeight) parts.push(...weightGrad(node, metaOf, p, gradWeight).map((part) => ({ ...part, out: 1 })));
  // grad bias: the output gradient summed over samples and positions
  if (gradBias) parts.push(...[sum({ name: node.name, op: node.op, args: [go, [0, 2, 3]], kwargs: {}, out: gradBias }, metaOf)].flat().map((part) => ({ ...part, out: 2 })));
  return parts;

  // grad input: every output window that read this pixel, through the matching weight
  function direct() {
    const refs = [go.ref, w.ref];
    const body = `${split4(inMeta.shape, ['n', 'c', 'h', 'w'])}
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
  out[i] = acc;`;
    return { code: kernel(refs.map(metaOf), gradInput, body), refs, numel: numel(gradInput.shape) };
  }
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
  const [x, kernelArg, strideArg, paddingArg, dilation] = node.args;
  if (JSON.stringify(pair(dilation, [1, 1])) !== '[1,1]') throw new Error(`${node.name} (${node.op}): dilation is not supported`);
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
      if (${isNan('v')} || (!bestNan && v > best)) { best = v; bi = j; bestNan = ${isNan('v')}; }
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
  const [go, x, kernelArg, strideArg, paddingArg, dilation, , indices] = node.args;
  if (JSON.stringify(pair(dilation, [1, 1])) !== '[1,1]') throw new Error(`${node.name} (${node.op}): dilation is not supported`);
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

/** WGSL computing `div` (the window's divisor) for output (oh, ow), per torch's avg_pool2d rules. With ceil_mode the last window
 *  may hang over the edge: `he`, `we` stop at the padded edge. */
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
  const [, countIncludePad = true, divisorOverride = null] = rest;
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
