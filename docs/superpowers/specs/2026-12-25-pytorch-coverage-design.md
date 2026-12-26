# Wider PyTorch model coverage (design, approved in chat 2026-12-25)

## Intent
Train many more ordinary PyTorch models on the browser GPUs, toward the "general PyTorch → WebGPU path" in
docs/plans.md. Measured on 62 cases (17 torchvision image models, small sequence models, layers, activations, losses):
13 pass today, meaning they export and every node gets a kernel. None of these were run on a GPU.

| In the way | Blocks |
|---|---|
| BatchNorm (running statistics, no kernel) | 11 of 17 image models |
| Basic maths: mean over everything, abs, sign, log, powers, min/max | 8 of 10 losses; Llama-style RMSNorm |
| Layers and options: GroupNorm, Conv1d, transposed convolution, upsampling, adaptive pooling, `ceil_mode`, `cat` of more than 7 | U-Nets, SqueezeNet, GoogLeNet, DenseNet, AlexNet, VGG |
| RNN / LSTM / GRU; attention dropout; stochastic depth | sequence models, `nn.TransformerEncoder`, ConvNeXt, EfficientNet |
| Constants made inside the model; indexing with a tensor | Swin, graph networks |

## Goals
- **57 of the 62 cases pass,** kept as a test. The other 5 are the non-goals below.
- Every new operation is checked on a real GPU against M3, and small models' exported steps against eager PyTorch.
- A small BatchNorm ResNet trains on MNIST across the PC and the Mac.
- Existing models export to the same graphs as today, byte for byte.

## Non-goals
3D convolution and pooling, FFT and complex numbers, `topk` routing, running sums (`cumsum`), random noise inside models
(VAEs), new datasets, more than one model input and one target, faster convolution kernels.

## Constraints
- `spec/ir.md` and `spec/protocol.md` stay the contract; a change there comes before the code.
- An unsupported model still fails with a clear message, never a silently wrong result.
- No new runtime dependency. `torchvision` is a test-only dependency (`dev` extra).
- Another agent works in the main checkout: this work stays in its own worktree, and GPU or LAN runs wait until the
  devices are free.

## Approaches
1. **Rewrite at export, kernels only for the rest (chosen).** One table in the exporter turns an operation into
   supported ones; M3 and the device then run the same simple graph. Least new WGSL, and most of it is checked without
   a GPU. Costs a few more kernels per step for some layers.
2. **A WGSL kernel per missing operation.** Fastest per layer, but ~25 kernels with their backward passes, each needing
   GPU checks on three devices.
3. **Another compiler (ONNX Runtime Web, TVM).** Large coverage, but it drops the exact match with M3 that
   verification, replay and simulation rely on.

## Design
**Rewrites** (`host/exporter/rewrites.py`), all prototyped against eager PyTorch:

| Operation | Becomes |
|---|---|
| batch norm, group norm | means and element-wise maths; group norm through the layer norm kernel |
| adaptive average pooling, nearest and bilinear upsampling, and their backwards | two matmuls with constant matrices |
| transposed convolution | the input gradient of an ordinary convolution; its backward the reverse |
| Conv1d | Conv2d with height 1 |
| indexing with integer tensors, and its backward | `embedding` and `index_put` on flattened rows |
| `cat` of more than 7 | nested `cat`s of at most 7 |
| stochastic depth (`bernoulli`) | the seeded dropout mask, so its rate is rounded to 1/256 like dropout's |
| LSTM | plain operations (the CPU-only fused one is turned off while tracing) |

**New kernels:** abs, sign, log, reciprocal, expm1, minimum, maximum, eq/ne between tensors, tensor power, fmod, amax;
`ceil_mode` in the pooling kernels.

**BatchNorm's running mean and variance are ordinary `param` entries** (changed from the chat, where a graph and
protocol change was expected: neither is needed). They come with the weights, each step's output replaces them, and
they go back with the weights and are averaged by samples trained. No gradient or optimizer touches them.
`spec/ir.md` and `spec/protocol.md` only get a sentence saying so.
- Under `fedopt` they are plainly averaged: a server optimizer could push a variance below zero.
- A layer in evaluation mode keeps its statistics fixed (they stay `const`).
- `momentum=None` (a cumulative average) is refused.
- `num_batches_tracked` is not sent; nothing reads it when `momentum` is set.

**Constants made inside a model** become `const` inputs named `const.<n>`, sent with the weights (graph version 3).

**Dropout anywhere:** the seed is added when the traced model asks for a mask, not only when it holds an `nn.Dropout`.

**Regression targets:** a float `y` trains; its accuracy is reported as 0.

**ResNet:** `mnist-resnet`, 3 residual stages (16, 32, 64 channels) with BatchNorm, `configs/mnist-resnet-lan.toml`.

## Known limits
- Deep BatchNorm networks amplify float noise: one rounding step on ResNet-50's input changes its update by about 3%
  (batch 2). Tests compare whole updates on small models only, and losses on deep ones.
- AlexNet and VGG need single buffers of 144 and 392 MiB, which some phones refuse.
- Convolution kernels are still direct, so big CNNs will be slow (docs/issues.md, M4).
- Hugging Face models are untested: the library isn't installed.

## Left to the builder
Rewrite internals, test model shapes, the exact ResNet block layout.
