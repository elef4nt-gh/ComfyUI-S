// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "ComfyUI-S",
    platforms: [.macOS(.v14)],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", exact: "3.33.0"),
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.0"),
        .package(url: "https://github.com/hummingbird-project/hummingbird.git", from: "2.0.0"),
        .package(url: "https://github.com/hummingbird-project/hummingbird-websocket.git", from: "2.0.0"),
        .package(url: "https://github.com/apple/swift-nio.git", from: "2.65.0"),
    ],
    targets: [
        .target(name: "ComfyStorage"),
        .target(name: "ConversionKernels", cSettings: [.define("ACCELERATE_NEW_LAPACK"), .unsafeFlags(["-ffp-contract=off"])],
                linkerSettings: [.linkedFramework("Accelerate")]),
        .target(name: "ModelConversion", dependencies: ["ConversionKernels"]),
        .target(
            name: "SDXLEngine",
            dependencies: [
                "ComfyStorage",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "Sources/SDXLEngine",
            exclude: ["LICENSE-mlx-swift-examples.txt"]
        ),
        .executableTarget(
            name: "comfyui-s-server",
            dependencies: [
                "ComfyStorage",
                "SDXLEngine",
                "ModelConversion",
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Hummingbird", package: "hummingbird"),
                .product(name: "HummingbirdWebSocket", package: "hummingbird-websocket"),
                .product(name: "NIOCore", package: "swift-nio"),
            ],
            path: "Sources/ComfySwiftServer"
        ),
        .executableTarget(
            name: "ComfyUI-S",
            dependencies: ["ComfyStorage", "ModelConversion"],
            path: "Sources/ComfySwiftApp"
        ),
        .testTarget(
            name: "SDXLEngineTests",
            dependencies: ["SDXLEngine", .product(name: "MLX", package: "mlx-swift")]
        ),
        .testTarget(
            name: "ComfySwiftServerTests",
            dependencies: ["comfyui-s-server"]
        ),
    ],
    swiftLanguageModes: [.v5]
)
