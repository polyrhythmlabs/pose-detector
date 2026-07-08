// Glue between the camera, the PoseMLKit pipeline, and the SwiftUI overlay.
// Inference runs synchronously on the camera queue (see CameraManager for the
// frame-dropping policy); only the finished OverlayState hops to the main actor.

import AVFoundation
import CoreVideo
import Foundation
import PoseMLKit
import SwiftUI

/// Everything the overlay needs from one processed frame.
struct OverlayState {
    var points: [CGPoint]        // 33 landmarks, frame-pixel coords
    var visibility: [Double]     // 33, in [0, 1]
    var frameSize: CGSize        // processed frame dimensions (portrait)
    var poseFlag: Double
    var latencyMs: Double
    var fps: Double
    var ranDetector: Bool
}

/// One frame's UI-relevant result. `errorMessage` is non-nil while inference itself is
/// failing (distinct from "no pose in frame").
struct FrameOutcome {
    var overlay: OverlayState?
    var errorMessage: String?
}

/// Owns the pipeline and per-frame stats; lives entirely on the camera queue.
private final class FrameProcessor {
    private let pipeline: PosePipeline
    private var smoothedFPS: Double = 0
    private var lastFrameTime: CFAbsoluteTime = 0
    private var lastHadPose = false
    private var lastError: String?

    init(pipeline: PosePipeline) {
        self.pipeline = pipeline
    }

    /// Returns nil when the UI state is unchanged (still idle, still same error) so
    /// no-pose frames don't wake the main actor 60x a second.
    func process(_ buffer: CVPixelBuffer) -> FrameOutcome? {
        let start = CFAbsoluteTimeGetCurrent()
        var errorMessage: String?
        var pose: PoseResult?
        do {
            pose = try pipeline.process(buffer)
        } catch {
            // A throw is a real inference failure (broken model, ANE fault) — surface
            // it, don't render it as "no pose".
            errorMessage = "Inference failed: \(error)"
        }
        let now = CFAbsoluteTimeGetCurrent()

        if lastFrameTime > 0 {
            let instant = 1.0 / max(now - lastFrameTime, 1e-6)
            smoothedFPS = smoothedFPS == 0 ? instant : 0.9 * smoothedFPS + 0.1 * instant
        }
        lastFrameTime = now

        // Publish every pose frame, the one frame where the pose disappears (to clear
        // the overlay), and error transitions; skip steady-state idle frames.
        let changed = pose != nil || lastHadPose || errorMessage != lastError
        lastHadPose = pose != nil
        lastError = errorMessage
        guard changed else { return nil }
        guard let pose else { return FrameOutcome(overlay: nil, errorMessage: errorMessage) }
        let overlay = OverlayState(
            points: pose.landmarks.imageXY.map { CGPoint(x: $0.x, y: $0.y) },
            visibility: pose.landmarks.visibility,
            frameSize: CGSize(
                width: CVPixelBufferGetWidth(buffer),
                height: CVPixelBufferGetHeight(buffer)),
            poseFlag: pose.poseFlag,
            latencyMs: (now - start) * 1000,
            fps: smoothedFPS,
            ranDetector: pose.ranDetector)
        return FrameOutcome(overlay: overlay, errorMessage: nil)
    }
}

@MainActor
final class PoseViewModel: ObservableObject {
    @Published var overlay: OverlayState?
    @Published var statusMessage: String?

    let camera = CameraManager()

    func start() async {
        guard await requestCameraAccess() else {
            statusMessage = "Camera access denied — enable it in Settings."
            return
        }
        let processor: FrameProcessor
        do {
            processor = FrameProcessor(pipeline: try Self.loadPipeline())
        } catch {
            statusMessage = "Failed to load models: \(error.localizedDescription)"
            return
        }
        camera.frameHandler = { [weak self] buffer in
            guard let outcome = processor.process(buffer) else { return }
            Task { @MainActor [weak self] in
                self?.overlay = outcome.overlay
                self?.statusMessage = outcome.errorMessage
            }
        }
        camera.configure()
        camera.start()
        statusMessage = nil
    }

    func stop() {
        camera.stop()
    }

    private func requestCameraAccess() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: return true
        case .notDetermined: return await AVCaptureDevice.requestAccess(for: .video)
        default: return false
        }
    }

    private static func loadPipeline() throws -> PosePipeline {
        // Xcode compiles the bundled .mlpackage sources to .mlmodelc resources.
        guard
            let detector = Bundle.main.url(
                forResource: "pose_detection", withExtension: "mlmodelc"),
            let landmark = Bundle.main.url(
                forResource: "pose_landmark_full", withExtension: "mlmodelc")
        else {
            throw NSError(
                domain: "PoseML", code: 1,
                userInfo: [
                    NSLocalizedDescriptionKey:
                        "compiled models missing from bundle — run `make coreml` before building"
                ])
        }
        return try PosePipeline(detectorURL: detector, landmarkURL: landmark)
    }
}
