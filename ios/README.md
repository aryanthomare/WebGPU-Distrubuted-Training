# The iPhone app (M12)

A native app that joins training runs as a device and runs mm/addmm/bmm on the GPU's neural accelerators
(design: `docs/superpowers/specs/2026-12-31-iphone-app-design.md`; plan: `docs/superpowers/plans/2026-12-31-iphone-app.md`).
It builds on the Mac only; this repo's Windows PC writes the code and syncs it over.

- `naga/`: naga (WGSL to Metal) as a static library. `bash naga/build.sh` on the Mac (needs Rust:
  `rustup target add aarch64-apple-ios aarch64-apple-darwin`) writes `naga/lib/WgdtNaga.xcframework`.
- `WGDT/`: the Swift package (`WGDTCore`): runtime, agent, encoding and Test mode, for iOS and macOS.

From the PC: `bash ios/sync-to-mac.sh`, then `ssh mac 'cd ~/wgdt-ios/ios/WGDT && swift test --no-parallel'` (the tests share one GPU: run in
parallel, long training command buffers starve the node checks until the driver resets the GPU and discards them).

## Test mode

Runs jobs this PC queues, with the host's current device code, shaders and fixtures, so nothing is reinstalled. Start a
host, run `wgdt-join <join URL> --test` on the Mac (`swift build -c release`, then `.build/release/wgdt-join`), and queue on the PC:

    curl -sk -X POST https://localhost:8443/bench/queue -d '[
      {"device": "wgdt-ios", "graph": "nanogpt-baby_b12.json", "steps": 100, "matmul": "bfloat16"},
      {"device": "wgdt-ios", "kind": "matmul", "graph": "mm", "M": 768, "K": 128, "N": 512, "kernel": "reg8"},
      {"device": "wgdt-ios", "kind": "check", "graph": "check", "fixture": "ops_losses"}]'

Results go to `runs/bench/<date>.jsonl`. Every job needs a `graph` (for the other kinds, any label). Kinds: `bench` (default),
`check` (a fixture against M3; `mismatches` is empty when it matches), `matmul`, and `msl` (Metal source; fields in
`ios/WGDT/Sources/WGDTCore/TestJobs.swift`).
