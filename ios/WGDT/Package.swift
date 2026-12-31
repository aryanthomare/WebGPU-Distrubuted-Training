// swift-tools-version: 6.0
// The iPhone app's device code (M12, docs/superpowers/specs/2026-12-31-iphone-app-design.md): runtime, agent, encoding,
// Test mode, and naga's WGSL-to-Metal bridge (ios/naga, built by ios/naga/build.sh). Builds for iOS and macOS.
import PackageDescription

let package = Package(
  name: "WGDT",
  platforms: [.iOS("26.0"), .macOS("26.0")],
  products: [.library(name: "WGDTCore", targets: ["WGDTCore"]), .executable(name: "wgdt-check", targets: ["wgdt-check"]),
             .executable(name: "wgdt-join", targets: ["wgdt-join"])],
  targets: [
    .binaryTarget(name: "WgdtNaga", path: "../naga/lib/WgdtNaga.xcframework"),
    .target(name: "WGDTCore", dependencies: ["WgdtNaga"]),
    .executableTarget(name: "wgdt-check", dependencies: ["WGDTCore"]),
    .executableTarget(name: "wgdt-join", dependencies: ["WGDTCore"]),
    .testTarget(name: "WGDTCoreTests", dependencies: ["WGDTCore"], resources: [.copy("Resources")]),
  ]
)
