// M10, device half: check a chunk against the graph's batch inputs and upload it to the GPU once.
// The runtime then copies B rows at a time from these buffers into the graph's batch inputs.

const BYTES = 4; // GPU storage element size (f32 / i32 / u32)
// shortcut: hard cap on steps per chunk so a host bug can't make the device encode millions of steps;
// raise it if a real model needs bigger chunks.
export const MAX_STEPS = 65536;
const numelOf = (shape) => shape.reduce((a, b) => a * b, 1);

/**
 * @param chunk Map<batch name, Tensor> with the same number of rows in each tensor
 * @returns { buffers: Map<batch name, GPUBuffer>, rows: number, rowBytes: Map<batch name, number> }
 */
export function uploadChunk(device, ir, chunk) {
  const b = ir.batch_size;
  const inputs = ir.inputs.filter((i) => i.role === 'batch');
  const missing = inputs.map((i) => i.batch_name).filter((n) => !chunk.has(n));
  if (missing.length) throw new Error(`chunk: missing ${missing.join(', ')}`);
  let rows;
  for (const i of inputs) {
    const t = chunk.get(i.batch_name);
    if (t.dtype !== i.dtype) throw new Error(`chunk ${i.batch_name}: dtype ${t.dtype} does not match the graph (${i.dtype})`);
    if (JSON.stringify(t.shape.slice(1)) !== JSON.stringify(i.shape.slice(1))) {
      throw new Error(`chunk ${i.batch_name}: row shape ${JSON.stringify(t.shape.slice(1))} does not match the graph ${JSON.stringify(i.shape.slice(1))}`);
    }
    if (rows !== undefined && t.shape[0] !== rows) throw new Error(`chunk: batch tensors have different row counts (${rows} vs ${t.shape[0]})`);
    rows = t.shape[0];
  }
  if (!rows) throw new Error('chunk has no rows');
  if (rows % b) throw new Error(`chunk has ${rows} rows, not a multiple of ${b} (the batch size)`);
  if (rows / b > MAX_STEPS) throw new Error(`chunk has ${rows / b} steps: too many steps (max ${MAX_STEPS})`);
  for (const i of inputs) {
    const bytes = chunk.get(i.batch_name).data.byteLength;
    if (bytes > device.limits.maxBufferSize) {
      throw new Error(`chunk ${i.batch_name} is ${bytes} bytes, more than this GPU's maxBufferSize (${device.limits.maxBufferSize})`);
    }
  }

  const buffers = new Map(), rowBytes = new Map();
  for (const i of inputs) {
    const t = chunk.get(i.batch_name);
    const buf = device.createBuffer({ size: t.data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buf, 0, t.data.buffer, t.data.byteOffset, t.data.byteLength);
    buffers.set(i.batch_name, buf);
    rowBytes.set(i.batch_name, numelOf(i.shape.slice(1)) * BYTES);
  }
  return { buffers, rows, rowBytes };
}
