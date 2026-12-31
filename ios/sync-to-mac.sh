#!/usr/bin/env bash
# Copy this checkout to ~/wgdt-ios on the Mac (the `mac` SSH host), where the iPhone app (ios/) builds and its tests run.
# Not git: the Mac's own clone belongs to other work. Build output on the Mac (ios/naga/target, ios/WGDT/.build) is kept.
set -euo pipefail
cd "$(dirname "$0")/.."
tar czf - --exclude=.git --exclude=node_modules --exclude=runs --exclude=.superpowers --exclude=__pycache__ \
  --exclude=ios/naga/target --exclude=ios/naga/lib --exclude=ios/WGDT/.build --exclude=certs --exclude=data \
  ios device dashboard fixtures host scripts spec \
  | ssh mac 'mkdir -p ~/wgdt-ios && cd ~/wgdt-ios && rm -rf device dashboard fixtures host scripts spec ios/shaders ios/WGDT/Sources ios/WGDT/Tests ios/naga/src && tar xzf -'
