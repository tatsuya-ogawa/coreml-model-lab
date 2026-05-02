// swift-tools-version: 5.9

import PackageDescription

let package = Package(
    name: "SharpCoreMLExample",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "SharpCoreMLExample", targets: ["SharpCoreMLExample"])
    ],
    targets: [
        .executableTarget(name: "SharpCoreMLExample")
    ]
)
