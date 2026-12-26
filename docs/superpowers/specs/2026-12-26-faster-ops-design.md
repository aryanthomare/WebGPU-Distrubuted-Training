# Faster index writes, running sums and reductions: design

**Why:** 17 training steps built around the new kernels were profiled on the RTX 5080 and the Mac M4 (2026-12-26). Three kernels
leave most of the GPU idle or do needless work, and take up to 98% of a step:

| Kernel (ms per call; RTX / Mac) | Now | Prototype |
|---|---|---|
| `index_put`, 8,192 rows x 128, 2,048 entries (an embedding's backward) | 1.63 / 14.1 | 0.015 / 0.05 |
| `index_put`, 50,257 x 384, 4,096 entries | 52 / 608 | 0.26 / 1.6 |
| `index_put`, 16,512 x 8, 64,512 entries (STFT's backward) | 8.9 / 70 | 0.009 / 0.03 |
| `cumsum`, one row of 1,048,576 | 49 / 68 | 0.2 / 0.17 |
| `mean` of 1,048,576 values into one | 5.7 / 5.5 | ~0.02 / - |

**Approved:** 2026-12-26 (design shown in the session, then "write the plan and build all three").

## Approaches
| | Trade-off |
|---|---|
| Index writes: atomic adds (compare and swap) | As fast in ordinary cases; 55 ms instead of 2 when every entry hits one row (RTX) |
| Index writes: sort the entries, then sum each run | Fixed order of additions; the sort alone costs more than the whole prototype |
| **Index writes: a linked list per target (chosen)** | Work grows with outputs + entries. All entries on one row: 4.3 ms instead of 2 on the RTX, 2.6 instead of 14.4 on the Mac |
| Split in the graph (`lower.js`, as long sums are today) | Only leading dims, and lengths with a suitable divisor |
| **Split in the kernel's generator (chosen)** | Any dims and lengths; one mechanism, so `splitSums` in `lower.js` goes away |

## Design
- **Scratch values.** A kernel generator may return several parts, of which some write a scratch value
  (`scratch: { name, dtype, shape }`, named `<node>#<what>`). It is planned, allocated and reused like any other value, lives only
  inside the node, and more than one part may write it. The graph format, the protocol and M3 don't change.
- **Index writes** (`index_put`, the `scatter` family): (1) the list heads are cleared; (2) one thread per entry puts itself at the
  front of its target's list with an atomic exchange; (3) one thread per target puts its list in ascending order; (4) one thread per
  output element walks its target's list.
  - Changed while building: step (3) was not in the approved design, which let sums differ by rounding between runs. The
    existing tests expect repeatable results, so entries are now added in their own order, as in M3.
  - A target with more than 1/32 of the entries that could aim at it is marked crowded and looks through them all, as before.
  - Small cases (up to 2^20 reads in all, or 32 entries per target's line) keep the single kernel: more passes cost more there.
- **Running sums** (`cumsum`, `logcumsumexp`): a long row is cut into blocks of about its square root. (1) one thread per block
  totals it; (2) one thread per block takes in the totals before it, then runs along the block.
- **Reductions** (`sum`, `mean`, `amax`, `amin`) with few outputs over many values: (1) partial results over blocks of the reduced
  values; (2) one thread per output combines its partials. Replaces `splitSums` and its option `splitSum`.

**Not changed:** `cumprod` and `prod` (a block's product can overflow where the running product doesn't), `cummax` / `cummin`,
sorting, convolution backward.

## Testing
Each kernel's direct tests run at sizes that take the new path, against values computed in float64; the family graphs and every
other fixture are compared with M3 on the RTX 5080 and the Mac M4. Then the 17 steps are profiled again, plus `bench_mlp`,
`nanogpt-baby` and `mnist-resnet`, which must not get slower.

Results: docs/benchmarks.md, "Index writes, running sums and reductions".
