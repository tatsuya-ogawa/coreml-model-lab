// swift-tools-version: 5.9

import PackageDescription

let package = Package(
    name: "DA3CoreMLExample",
    platforms: [
        .macOS(.v13)
    ],
    products: [
        .executable(name: "DA3CoreMLExample", targets: ["DA3CoreMLExample"])
    ],
    targets: [
        .executableTarget(name: "DA3CoreMLExample")
    ]
)
