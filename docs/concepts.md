# Concepts

Plain explanations of the core ideas. Reference material, not decisions (those live in [assumptions.md](assumptions.md)).

## What a graph is

A **graph** is a recipe for one training step, written as a list of small maths operations and the data
flowing between them. It holds no numbers itself. It describes *what to compute and in what order*;
the weights and data are plugged in when it runs.

### The pieces
- **Nodes:** single operations ("multiply these two matrices", "apply tanh to every element"). Each one is a
  PyTorch ATen operation, and each maps to one GPU kernel.
- **Edges:** tensors (arrays of numbers) flowing from one node's output into another's input. Each has a fixed
  shape and type, such as `[8, 16] float32`.
- **Inputs:** what you plug in each time it runs, each tagged with a role:
  - **params:** the weights (`0.weight`, `0.bias`, `2.weight`, `2.bias`)
  - **batch:** `x` (inputs) and `y` (labels)
  - **hyperparams:** for example the learning rate
- **Outputs:** what you take away: the **new params** and the **loss**.

### Example: the spiral MLP's training step
Model `Linear(2,16) → Tanh → Linear(16,3)`, cross-entropy loss, SGD, batch size B = 8.
Illustrative; the real trace may name or split operations a little differently.

```
INPUTS   w1[16,2] b1[16] w2[3,16] b2[3]   (params)
         x[8,2] y[8]                      (batch)
         lr                               (hyperparam)

FORWARD  (compute the prediction and the loss)
  h_pre  = addmm(b1, x, t(w1))            [8,16]   first layer: x·w1ᵀ + b1
  h      = tanh(h_pre)                     [8,16]
  logits = addmm(b2, h, t(w2))             [8,3]    second layer
  logp   = _log_softmax(logits, dim=1)     [8,3]
  loss   = nll_loss(logp, y)               []       one number

BACKWARD (how much each weight contributed to the error, i.e. the gradients)
  g_logits = _log_softmax_backward(nll_loss_backward(logp, y), logp)   [8,3]
  g_w2     = mm(t(g_logits), h)            [3,16]
  g_b2     = sum(g_logits, dim=0)          [3]
  g_h      = mm(g_logits, w2)              [8,16]
  g_hpre   = tanh_backward(g_h, h)         [8,16]
  g_w1     = mm(t(g_hpre), x)              [16,2]
  g_b1     = sum(g_hpre, dim=0)            [16]

UPDATE   (SGD: weight = weight − lr × gradient)
  new_w1 = sub(w1, mul(g_w1, lr))    ... same for b1, w2, b2

OUTPUTS  new_w1 new_b1 new_w2 new_b2 (params), loss
```
About 25 nodes using around 12 distinct operation types. (The real trace from the spike is longer, 62 nodes
and 21 ops, because PyTorch's core decompositions split the loss and `tanh_backward` into smaller pieces;
see the spike results in assumptions.md.) The distinct types (`addmm`, `tanh`, `tanh_backward`,
`mm`, `sum`, `sub`, `mul`, …) are the kernels M4 has to write.

### What it looks like in our JSON IR (sketch, not the spec)
```json
{
  "version": 1,
  "inputs": [
    {"name": "w1", "role": "param", "state_dict": "0.weight", "shape": [16,2], "dtype": "float32"},
    {"name": "x",  "role": "batch", "shape": [8,2], "dtype": "float32"},
    {"name": "y",  "role": "batch", "shape": [8],   "dtype": "int64"},
    {"name": "lr", "role": "hyper", "shape": [],    "dtype": "float32"}
  ],
  "nodes": [
    {"op": "aten.t",      "args": ["w1"],                  "out": "t0",    "shape": [2,16]},
    {"op": "aten.addmm",  "args": ["b1", "x", "t0"],       "out": "h_pre", "shape": [8,16]},
    {"op": "aten.tanh",   "args": ["h_pre"],               "out": "h",     "shape": [8,16]},
    {"op": "aten._log_softmax", "args": ["logits", 1, false], "out": "logp", "shape": [8,3]}
  ],
  "outputs": [
    {"name": "new_w1", "role": "param", "replaces": "w1"},
    {"name": "loss",   "role": "loss"}
  ]
}
```

### What a graph does *not* contain
- **Weight values or data.** Those are separate binary objects that get plugged in.
- **N, the chunk size, or loops.** It's one step; the runtime repeats it.
- **Anything device-specific.** The same file runs on every device and in M3 (Python).

### How it's made (M2) and used (M3, M5)
- **Made:** the tracer (`make_fx`) runs your PyTorch training-step function once with placeholder tensors,
  which have shapes but no real values, and **records every ATen operation it performs**, in order.
  That recording is the graph.
- **Run on a device (M5):** create one GPU buffer per edge, load params and the batch into the input buffers,
  then go through the nodes in order and dispatch each one's kernel. After the last node, the `new_*` outputs
  become the next step's params. That repeats N times.
- **Run in Python (M3):** the same list of nodes, but each op name calls the matching torch function. That's why
  M3 gives the trusted answer the GPU is checked against.

### Federated averaging vs gradient averaging
With the optimizer inside the graph, a device runs all N steps on its own (forward → backprop → update, N times)
and sends only its **final weights** at the end of the round; the host averages weights. Gradients never leave
the device. Sending **gradients** every batch for the host to apply is a different algorithm (synchronous gradient
averaging), parked in [future.md](future.md).
