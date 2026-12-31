#!/usr/bin/env bash
# Build naga's bridge (src/lib.rs) as a static library for iOS and macOS, packed as lib/WgdtNaga.xcframework for ios/WGDT.
# Run on the Mac: ios/naga/build.sh
set -euo pipefail
cd "$(dirname "$0")"
source "$HOME/.cargo/env"
for t in aarch64-apple-ios aarch64-apple-darwin; do
  IPHONEOS_DEPLOYMENT_TARGET=26.0 MACOSX_DEPLOYMENT_TARGET=26.0 cargo build --release --target "$t"
done
rm -rf lib && mkdir -p lib
xcodebuild -create-xcframework \
  -library target/aarch64-apple-ios/release/libwgdt_naga.a -headers include \
  -library target/aarch64-apple-darwin/release/libwgdt_naga.a -headers include \
  -output lib/WgdtNaga.xcframework
