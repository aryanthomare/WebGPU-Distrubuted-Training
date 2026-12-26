# IR spec (graph format)

**Status:** draft v0 (graph versions 2 and 3). **Written by:** M2 Exporter (Python). **Read by:** M3 Reference interpreter (Python),
M5 Runtime (JS). Tensor dtypes and bytes: [encoding.md](encoding.md). Concepts: [docs/concepts.md](../docs/concepts.md).

## New choices this draft makes (review these)
Everything else follows decisions already in [docs/assumptions.md](../docs/assumptions.md).
1. **Tagged values in arguments:** a tensor reference is `{"ref": "name"}`, so it can never be confused with a
   literal. Non-finite floats are `{"float": "inf"}` / `"-inf"` / `"nan"`, and dtypes are `{"dtype": "float32"}`.
2. **Device-only keyword arguments are dropped** by the exporter (`device`, `layout`, `pin_memory`,
   `memory_format`) after checking they hold their defaults. Anything else is an export error.
3. **A top-level `ops` list** names every distinct op in the graph, so a device can report unsupported ops
   right after loading, before it allocates anything.
4. **No in-place ops:** the graph is purely functional. Every node writes a new tensor.
5. **Multi-output nodes (version 2):** an op that returns several tensors (convolution backward, max pooling) is one
   node with `outs` instead of `out`; each output has its own name, so references stay plain `{"ref": "<name>"}`.
6. **Constants and optimizer state (version 3):** two more input roles. `const` is a model buffer that never
   changes (a causal mask). `state` is optimizer state (Adam's averages, a step count) carried from one step to the
   next. State is **all zeros whenever weights are set** (the start of a round) and never leaves the device.
7. **Dropout (version 4):** a `hyper` and a `state` input may be `int32` (the dropout `seed`, and a `dropout.step`
   counter the graph adds 1 to each step), read by the op `wgdt.dropout_mask.default` (below). A graph has them only
   when the model has dropout.

## What a graph is
One training step for one batch: **params + batch + hyperparams in → new params + loss out**. The runtime runs it
N times per chunk, feeding each step's new params into the next ([assumptions.md](../docs/assumptions.md)).
A graph holds no tensor values. Weights and data arrive separately as tensor sets ([encoding.md](encoding.md)).

## Top level
```json
{
  "format": "wgdt-ir",
  "version": 2,
  "torch_version": "2.13.0",
  "batch_size": 8,
  "inputs":  [ ... ],
  "nodes":   [ ... ],
  "outputs": [ ... ],
  "ops":     ["aten._log_softmax.default", "aten.addmm.default", "..."]
}
```
| Field | Meaning |
|---|---|
| `format`, `version` | Always `"wgdt-ir"`; version 4 when it has an `int32` `hyper` or `state` input (dropout), else 3 when it has a `const` or `state` input, else 2 |
| `torch_version` | The torch version that traced it (pinned 2.13.0) |
| `batch_size` | B. Every batch input's first dimension equals B |
| `inputs` | The graph's inputs, in call order |
| `nodes` | Operations in **execution order** (a valid topological order) |
| `outputs` | What the step returns |
| `ops` | The sorted, distinct `op` values used in `nodes` |

## Inputs
```json
{"name": "p_1",  "role": "param", "state_dict": "0.weight", "dtype": "float32", "shape": [16, 2]}
{"name": "x_1",  "role": "batch", "batch_name": "x",        "dtype": "float32", "shape": [8, 2]}
{"name": "y_1",  "role": "batch", "batch_name": "y",        "dtype": "int64",   "shape": [8]}
{"name": "lr_1", "role": "hyper", "hyper_name": "lr",       "dtype": "float32", "shape": []}
{"name": "b_1",  "role": "const", "state_dict": "h.0.attn.mask", "dtype": "float32", "shape": [1, 1, 64, 64]}
{"name": "s_1",  "role": "state", "state_name": "adamw.m.0.weight", "dtype": "float32", "shape": [16, 2]}
```
| Role | Filled from | Link field |
|---|---|---|
| `param` | the weights tensor set; after step 1, the previous step's output | `state_dict`: the key in the weights set |
| `batch` | the next B rows of the chunk (or the probe batch) | `batch_name`: the tensor name in the chunk set |
| `hyper` | a value in the `job` message ([protocol.md](protocol.md)), as a scalar tensor | `hyper_name`: the key in the job's `hyper` object |
| `const` (version 3) | the weights tensor set, every step (it has no output) | `state_dict`: the key in the weights set, a name no param uses |
| `state` (version 3) | zeros when weights are set; after that, the previous step's output | `state_name`: a name for logs and tests |

`name` is the graph's internal name (from the tracer). The link fields are the names the outside world uses.
A tensor the model makes itself (`torch.tensor([0, 2])` in its forward pass, a plain attribute, an interpolation matrix
the exporter writes) is also a `const`: `state_dict` is then `const.<n>`, counted from 0. So is a frozen parameter
(`requires_grad=False`), under its own `state_dict` name: it is sent with the weights and never trained.

A `param` need not be trained: BatchNorm's running mean and variance are `param` entries (after the trained ones) that
each step's output replaces with the layer's new running value, with no gradient or optimizer involved. To a runtime they
are like any other param. In a layer that is in evaluation mode they never change, and are `const`.

## Nodes
```json
{"name": "addmm", "op": "aten.addmm.default",
 "args": [{"ref": "p_2"}, {"ref": "x_1"}, {"ref": "permute"}], "kwargs": {},
 "out": {"dtype": "float32", "shape": [8, 16]}}
```
- `name`: unique across inputs and nodes.
- `op`: the ATen op with its overload, `aten.<op>.<overload>`, exactly as traced. Its meaning is PyTorch's. M3 runs it
  as `torch.ops.aten.<op>.<overload>`, and M5 maps it to a kernel.
- `args` and `kwargs`: values, encoded as below.
- `out`: the dtype and shape of the single output. Shapes are always concrete integers.

A node whose op returns several tensors has **`outs`** instead of `out`: one entry per output, in the op's return
order, each `{"name": "<name>", "dtype": …, "shape": […]}`, or `null` for an output the graph never uses (for example
the input gradient of the first convolution, which its `output_mask` turns off). Every output name is unique across
inputs, nodes and other outputs, and later nodes reference it like any value: `{"ref": "<name>"}`. The node's own
`name` is not a value and can't be referenced.
```json
{"name": "max_pool2d_with_indices", "op": "aten.max_pool2d_with_indices.default",
 "args": [{"ref": "relu"}, [2, 2], [2, 2]], "kwargs": {},
 "outs": [{"name": "getitem", "dtype": "float32", "shape": [8, 8, 12, 12]},
          {"name": "getitem_1", "dtype": "int64", "shape": [8, 8, 12, 12]}]}
```

### Values in `args` / `kwargs`
| Value | JSON | Example from the spiral graph |
|---|---|---|
| tensor | `{"ref": "<name>"}` | `{"ref": "addmm_1"}` |
| int, bool | number / `true` / `false` | `1`, `false` (`_log_softmax(x, 1, false)`) |
| finite float | number | `-1.0` (`scatter.value`) |
| non-finite float | `{"float": "inf" \| "-inf" \| "nan"}` | (attention masks, later) |
| list | JSON array | `[1, 0]` (`permute`), `[]` (`sum` over all dims) |
| string (an op's option) | JSON string | `"tanh"` (`gelu`'s `approximate`) |
| none | `null` | |
| dtype | `{"dtype": "<name>"}` | `{"dtype": "float32"}` (`_to_copy`) |

Allowed dtypes are the logical dtypes of [encoding.md](encoding.md): `float32`, `int32`, `int64`, `bool`
(`uint8` reserved). On the GPU they follow the encoding rules (int64 → int32, bool → u32).

### Exporter rules (export fails otherwise)
- No in-place or `out=` ops, and no random ops except those built from `wgdt.dropout_mask.default` (below). No buffers updated that aren't params
  (BatchNorm's running statistics are, see Inputs; `num_batches_tracked` is left out, and `momentum=None`, which needs it,
  is refused).
- Device-only kwargs (`device`, `layout`, `pin_memory`, `memory_format`) are dropped only if they hold their defaults
  (`cpu`, `strided`, `False`, `preserve_format` / `contiguous_format`).
- Multi-output ops become one node with `outs`: the traced `operator.getitem` nodes are folded in, and each output
  takes its getitem's name. An output with no getitem (unused) is `null`. A getitem anywhere else is an export error.
- Every int constant and shape fits in int32.

## Outputs
```json
{"ref": "sub_2", "role": "param", "replaces": "p_1"}
{"ref": "div",   "role": "loss"}
```
- Each `param` input is replaced by exactly one `param` output, with the same dtype and shape.
- Each `state` input is replaced by exactly one `state` output (`{"ref", "role": "state", "replaces"}`), with the
  same dtype and shape.
- Exactly one `loss` output: `float32`, shape `[]`.

## Running a graph (M3 and M5 must agree)
1. Check `format` and `version`, and that every entry in `ops` is supported. If not, report all unsupported ops at once.
2. Bind the inputs: params from the weights set (step 1) or the previous step's outputs; batch inputs from the
   next B rows of the chunk; hypers from the job; consts from the weights set; state from zeros (the first step
   after weights are set) or the previous step's outputs. State continues across the probe and every chunk part of
   a round, because weights are set once per round.
3. Run the nodes in order. Each one reads earlier values and writes a new tensor. Values are packed (row-major,
   contiguous), so a `view` of any value is valid; a runtime whose tensors can be strided makes them contiguous first.
4. Collect the outputs. The `param` and `state` outputs become the next step's inputs; record `loss`.
5. Repeat for N steps. Return the final params (as a weights set, without consts or state) and the losses.

## Validation (M3 checks every graph it loads)
Names are unique (inputs, single-output nodes, and every non-null `outs` name); every `ref` points to an input or a
value of an earlier node (a single-output node's name or one of its non-null `outs` names); a node has exactly one of
`out` and `outs`; every dtype is allowed; every shape is concrete;
`ops` equals the set of node ops; the outputs follow the rules above; batch inputs' first dimension equals `batch_size`;
`const` and `state` inputs appear only in a version 3 or 4 graph; `int32` `hyper` and `state` inputs only in a version 4
graph; a `const` and a `param` never share a `state_dict` name.

## Example
The spiral MLP's step (from the tracing spike): 7 inputs (4 params, `x`, `y`, `lr`), 62 nodes, 21 ops, 5 outputs.
The first nodes:
```json
{"name": "permute", "op": "aten.permute.default", "args": [{"ref": "p_1"}, [1, 0]], "kwargs": {}, "out": {"dtype": "float32", "shape": [2, 16]}}
{"name": "addmm",   "op": "aten.addmm.default",   "args": [{"ref": "p_2"}, {"ref": "x_1"}, {"ref": "permute"}], "kwargs": {}, "out": {"dtype": "float32", "shape": [8, 16]}}
{"name": "tanh",    "op": "aten.tanh.default",    "args": [{"ref": "addmm"}], "kwargs": {}, "out": {"dtype": "float32", "shape": [8, 16]}}
{"name": "_to_copy","op": "aten._to_copy.default","args": [{"ref": "sum_1"}], "kwargs": {"dtype": {"dtype": "float32"}}, "out": {"dtype": "float32", "shape": []}}
```

## Tests
`fixtures/ir/spiral_mlp/` holds the exported graph, a weights set, one probe batch, a 5-step chunk, and the expected
weights and losses after the probe and after the chunk, all produced by M3 (`python -m scripts.make_fixtures`). Checks:
- M3 loads and validates the graph, matches the traced graph exactly, and matches eager PyTorch within 1e-6
  (core decompositions reorder arithmetic, so eager differs in the last bits).
- M5 matches within the verification tolerance ([assumptions.md](../docs/assumptions.md)).
- For each op, the kernel tests use torch-generated inputs and outputs ([encoding.md](encoding.md) format).

## Versioning
`version` changes when the structure changes (for example adding multi-output ops or new roles such as buffers).
Version 2 added multi-output nodes (`outs`). Version 3 added the `const` and `state` roles; it changes nothing else,
so a runtime that reads version 3 also reads version 2. Runtimes refuse a version they don't know, so an older device page
asks for a reload rather than misreading the graph.
Version 4 lets `hyper` and `state` inputs be `int32`, for dropout; a runtime that reads version 4 reads 2 and 3.
A new op is **not** a version change: it's just a new name in `ops` that older runtimes report as unsupported.

## Op `wgdt.dropout_mask.default` (version 4)
The one op outside `aten`: a dropout mask, the same bits in M3 and on every device. Args, in order: `seed` (ref, int32
scalar), `step` (ref, int32 scalar), the output shape (ints), `p` (float), `stream` (int: which dropout in the graph),
`threshold` t = round(p × 256) with 0 < t < 256, and `scale` = float32(1 / (1 − t / 256)). Output: float32, the given shape.
- `seed` and `step` are used as unsigned 32-bit words (their int32 bits).
- Element e: Threefry2x32 with 20 rounds, key (seed, stream), counter (step, floor(e / 8)), gives words w0, w1. Its
  byte b = e mod 8 is byte b of w0 for b < 4, else byte b − 4 of w1, least significant byte first. The element is
  `scale` when that byte is >= t, else 0. So 8 elements share one Threefry call, and the rate that runs is t / 256.
- Threefry2x32-20, all arithmetic mod 2^32: rotations R = [13, 15, 26, 6, 17, 29, 16, 24];
  ks = [k0, k1, k0 ^ k1 ^ 0x1BD11BDA]; x0 = c0 + ks[0], x1 = c1 + ks[1]; for round i = 0..19:
  x0 += x1, x1 = rotl(x1, R[i mod 8]) ^ x0, and after rounds 3, 7, 11, 15, 19 (j = (i + 1) / 4):
  x0 += ks[j mod 3], x1 += ks[(j + 1) mod 3] + j.
- Test vectors (Random123), key / counter → words: (0, 0) / (0, 0) → (0x6b200159, 0x99ba4efe);
  (0xffffffff, 0xffffffff) / (0xffffffff, 0xffffffff) → (0x1cb996fc, 0xbb002be7);
  (0x13198a2e, 0x03707344) / (0x243f6a88, 0x85a308d3) → (0xc4923a9c, 0x483df7a0).
- The exporter writes `x * mask` for each dropout, so the gradient multiplies by the same mask. It refuses a mask of
  2^32 elements or more.
- The same op stands for any Bernoulli draw in a model (stochastic depth, the dropout between LSTM layers): `mask > 0`
  is 1 with probability 1 − t / 256. A draw that keeps with probability q has t = round((1 − q) × 256); with t = 0 or
  256 it is all ones or zeros and there is no mask. The model's own scaling by 1 / q stays as it wrote it.
- Other random numbers are built from it too. A mask of shape (16, ...) with t = 128 is 16 fair bits per element, bit k
  worth 2^k: a whole number u in 0..65535. Uniform numbers are (u + 0.5) / 65536; normal ones are entry u of a `const` table,
  sqrt(2) * erfinv(2 (u + 0.5) / 65536 - 1).
