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
            ]
        ),
    ]
)
