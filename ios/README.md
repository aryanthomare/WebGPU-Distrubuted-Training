# The iPhone app (M12)

A native app that joins training runs as a device and runs mm/addmm/bmm on the GPU's neural accelerators
(design: `docs/superpowers/specs/2026-12-31-iphone-app-design.md`; plan: `docs/superpowers/plans/2026-12-31-iphone-app.md`).
It builds on the Mac only; this repo's Windows PC writes the code and syncs it over.

- `naga/`: naga (WGSL to Metal) as a static library. `bash naga/build.sh` on the Mac (needs Rust:
  `rustup target add aarch64-apple-ios aarch64-apple-darwin`) writes `naga/lib/WgdtNaga.xcframework`.
- `WGDT/`: the Swift package (`WGDTCore`): runtime, agent, encoding and Test mode, for iOS and macOS.

From the PC: `bash ios/sync-to-mac.sh`, then `ssh mac 'cd ~/wgdt-ios/ios/WGDT && swift test --no-parallel'` (the tests share one GPU: run in
parallel, long training command buffers starve the node checks until the driver resets the GPU and discards them).
