// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "Qwen4HybridKit",
    platforms: [
        .iOS("27.0"),
        .macOS("27.0"),
    ],
    products: [
        .library(name: "CQwen4HybridEngine", targets: ["CQwen4HybridEngine"]),
        .library(name: "Qwen4HybridKit", targets: ["Qwen4HybridKit"]),
        .library(name: "Qwen4FoundationModels", targets: ["Qwen4FoundationModels"]),
    ],
    targets: [
        .target(
            name: "CQwen4HybridEngine",
            path: "SwiftPM/Sources/CQwen4HybridEngine",
            publicHeadersPath: "include",
            cxxSettings: [
                .headerSearchPath("../../../research/qwen4/m6_ane"),
                // Library consumers may host other CoreAI models (e.g. GLiClass / LFM3-Omni) whose
                // cached specializations would crash MPSGraph if a dyld constructor mutated
                // MPSGRAPH_ANE_BONDED_COMPILE_MODE on app launch before Qwen4 is selected.
                .define("Q4H_DISABLE_EARLY_CONSTRUCTOR"),
            ],
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("MetalPerformanceShaders"),
                .linkedFramework("Foundation"),
                .linkedFramework("Accelerate"),
                .linkedLibrary("c++"),
            ]
        ),
        .target(
            name: "Qwen4HybridKit",
            dependencies: ["CQwen4HybridEngine"],
            path: "SwiftPM/Sources/Qwen4HybridKit",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .target(
            name: "Qwen4FoundationModels",
            dependencies: ["Qwen4HybridKit"],
            path: "SwiftPM/Sources/Qwen4FoundationModels"
        ),
        .testTarget(
            name: "Qwen4FoundationModelsTests",
            dependencies: ["Qwen4FoundationModels", "Qwen4HybridKit"],
            path: "SwiftPM/Tests/Qwen4FoundationModelsTests"
        ),
    ],
    cxxLanguageStandard: .gnucxx17
)
