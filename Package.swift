// swift-tools-version:6.4
import PackageDescription

// CMake builds and probes the C library, as for every other binding, and SwiftPM links the artifact
// bundle it produced. A checkout points `STRINGZILLA_SWIFT_ARTIFACT` at the one
// `cmake --build --preset swift` wrote, relative to this directory; everyone else downloads the
// release's, whose checksum the release workflow writes.
let release = "https://github.com/ashvardanian/StringZilla/releases/download/v6.0.0-rc.1"
let checksum = "0000000000000000000000000000000000000000000000000000000000000000"

let library: Target =
    if let artifact = Context.environment["STRINGZILLA_SWIFT_ARTIFACT"] {
        .binaryTarget(name: "StringZillaC", path: artifact)
    }
    else {
        .binaryTarget(name: "StringZillaC", url: "\(release)/StringZillaC.artifactbundle.zip", checksum: checksum)
    }

let package = Package(
    name: "StringZilla",
    platforms: [
        .macOS(.v26),
        .iOS(.v26),
        .tvOS(.v26),
        .watchOS(.v26),
        .visionOS(.v26),
    ],
    products: [
        .library(name: "StringZilla", targets: ["StringZilla"])
    ],
    targets: [
        library,
        .target(
            name: "StringZilla",
            dependencies: ["StringZillaC"],
            path: "swift",
            exclude: ["Test.swift", "README.md"],
            sources: ["StringProtocol+StringZilla.swift"]
        ),
        .testTarget(
            name: "StringZillaTests",
            dependencies: ["StringZilla"],
            path: "swift",
            exclude: ["StringProtocol+StringZilla.swift", "README.md"],
            sources: ["Test.swift"]
        ),
    ]
)
