// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "Skydive",
    platforms: [
        .macOS(.v26),
    ],
    products: [
        .library(
            name: "SkydiveCore",
            targets: ["SkydiveCore"]
        ),
        .executable(
            name: "skydive-app",
            targets: ["SkydiveApp"]
        ),
        .executable(
            name: "skydive",
            targets: ["SkydiveCLI"]
        ),
    ],
    targets: [
        .target(
            name: "SkydiveCore",
            path: "Sources/SkydiveCore",
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("FoundationModels"),
                .linkedFramework("Speech"),
                .linkedFramework("AVFAudio"),
                .linkedFramework("CoreAudio"),
                .linkedFramework("AudioToolbox"),
                .linkedFramework("IOKit"),
                .linkedFramework("AppKit"),
                .linkedFramework("ApplicationServices"),
                .linkedFramework("ScreenCaptureKit"),
                .linkedFramework("Carbon"),
                .linkedFramework("Metal"),
            ]
        ),
        .executableTarget(
            name: "SkydiveApp",
            dependencies: ["SkydiveCore"],
            path: "Sources/SkydiveApp",
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("SwiftUI"),
                .linkedFramework("Carbon"),
                .linkedFramework("IOKit"),
            ]
        ),
        .executableTarget(
            name: "SkydiveCLI",
            dependencies: ["SkydiveCore"],
            path: "Sources/SkydiveCLI"
        ),
        .testTarget(
            name: "SkydiveCoreTests",
            dependencies: ["SkydiveCore"],
            path: "Tests/SkydiveCoreTests"
        ),
    ]
)
