// End-to-end pipeline checks against the real exported .mlpackage models (skipped when
// models/coreml is empty — run `make coreml` first). The synthetic-frame test validates
// model loading, input/output feature names, and the full frame path; set
// POSEML_TEST_IMAGE=/path/to/person.jpg to also assert a real pose end-to-end (the Swift
// analogue of `make pose`).

import CoreImage
import XCTest

@testable import PoseMLKit

final class PipelineIntegrationTests: XCTestCase {
    static let repoRoot = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()  // -> PoseMLKitTests/
        .deletingLastPathComponent()  // -> Tests/
        .deletingLastPathComponent()  // -> PoseMLKit/
        .deletingLastPathComponent()  // -> ios/
        .deletingLastPathComponent()  // -> repo root
    static let detectorURL = repoRoot.appending(path: "models/coreml/pose_detection.mlpackage")
    static let landmarkURL = repoRoot.appending(path: "models/coreml/pose_landmark_full.mlpackage")

    // Compile once for the whole suite; MLModel.compileModel takes a few seconds.
    static let pipeline: Result<PosePipeline, Error> = {
        Result {
            guard FileManager.default.fileExists(atPath: detectorURL.path) else {
                throw XCTSkip("models/coreml not built — run `make coreml`")
            }
            return try PosePipeline(detectorURL: detectorURL, landmarkURL: landmarkURL)
        }
    }()

    private func makePipeline() throws -> PosePipeline {
        let pipeline = try Self.pipeline.get()
        pipeline.reset()
        return pipeline
    }

    func testNoPersonInSyntheticFrame() throws {
        let pipeline = try makePipeline()
        // A flat gray frame exercises letterbox -> detector -> decode; no person expected.
        let frame = makeBGRABuffer(width: 640, height: 480) { _, _ in (128, 128, 128) }

        for _ in 0..<2 {  // twice: also covers the "no track -> detector again" path
            XCTAssertNil(try pipeline.process(frame))
        }
    }

    func testRealImageEndToEnd() throws {
        let pipeline = try makePipeline()
        guard let path = ProcessInfo.processInfo.environment["POSEML_TEST_IMAGE"] else {
            throw XCTSkip("set POSEML_TEST_IMAGE=/path/to/person.jpg for the full check")
        }
        let image = try XCTUnwrap(CIImage(contentsOf: URL(fileURLWithPath: path)))
        let w = Int(image.extent.width), h = Int(image.extent.height)
        let frame = makeBGRABuffer(width: w, height: h) { _, _ in (0, 0, 0) }
        CIContext(options: [.workingColorSpace: NSNull()])
            .render(image, to: frame, bounds: image.extent, colorSpace: nil)

        // Frame 1 runs the detector; frame 2 must ride the tracking fast path.
        let first = try XCTUnwrap(try pipeline.process(frame), "no pose found in test image")
        XCTAssertTrue(first.ranDetector)
        XCTAssertGreaterThanOrEqual(first.poseFlag, 0.5)
        let visible = first.landmarks.visibility.filter { $0 >= 0.5 }.count
        XCTAssertGreaterThanOrEqual(visible, 20, "only \(visible)/33 landmarks visible")

        let second = try XCTUnwrap(try pipeline.process(frame))
        XCTAssertFalse(second.ranDetector, "tracking should skip the detector")
        // Same still frame -> the tracked-ROI result should agree with the detector-seeded
        // one to within a few pixels.
        for i in 0..<33 {
            XCTAssertEqual(
                second.landmarks.imageXY[i].x, first.landmarks.imageXY[i].x, accuracy: 10.0)
            XCTAssertEqual(
                second.landmarks.imageXY[i].y, first.landmarks.imageXY[i].y, accuracy: 10.0)
        }
    }
}
