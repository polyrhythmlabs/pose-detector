// swift-tools-version:5.10
import PackageDescription

let package = Package(
    name: "PoseMLKit",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [
        .library(name: "PoseMLKit", targets: ["PoseMLKit"])
    ],
    targets: [
        .target(name: "PoseMLKit"),
        .testTarget(
            name: "PoseMLKitTests",
            dependencies: ["PoseMLKit"],
            resources: [.copy("Fixtures")]
        ),
    ]
)
