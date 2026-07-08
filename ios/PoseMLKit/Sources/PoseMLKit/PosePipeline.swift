// The two-stage BlazePose pipeline, driven directly through MLModel (not Vision — the
// two-model tracking loop doesn't fit Vision's one-request shape, and direct MLModel
// keeps full control over compute units and buffers). Swift analogue of
// python/poseml/pipeline/run.py plus the detector-skip tracking loop:
//
//   frame -> [detector? only when not tracking] -> ROI -> crop -> landmark model
//         -> image-space landmarks; aux points 33/34 + pose_flag seed the next frame's
//            ROI so steady-state frames run ONE model, not two.
//
// Not thread-safe: call process(_:) from a single serial queue (it carries tracking
// state frame to frame).

import CoreML
import CoreVideo
import Foundation

public enum PoseMLError: Error, CustomStringConvertible {
    /// The loaded model doesn't expose a required input/output feature — wrong build?
    case missingModelFeature(model: String, feature: String, available: [String])
    /// The model's image input isn't the square constraint the pipeline assumes.
    case unsupportedImageInput(model: String, detail: String)

    public var description: String {
        switch self {
        case let .missingModelFeature(model, feature, available):
            return "\(model) model is missing feature '\(feature)' (has: \(available)) — "
                + "re-export with `make coreml`?"
        case let .unsupportedImageInput(model, detail):
            return "\(model) model image input unsupported: \(detail)"
        }
    }
}

public struct PoseResult: Sendable {
    public var landmarks: PoseLandmarks
    /// 33 metric (x, y, z) world landmarks, camera-centered.
    public var worldLandmarks: [SIMD3<Double>]
    /// Pose-presence confidence in [0, 1] from the landmark model.
    public var poseFlag: Double
    /// The ROI the landmark model saw (image pixels).
    public var roi: ROIRect
    /// True when this frame ran the detector (tracking miss), false on the fast path.
    public var ranDetector: Bool
}

public final class PosePipeline {
    public struct Config: Sendable {
        /// Below this pose_flag the track is dropped and the detector re-runs next frame.
        public var minTrackingConfidence = 0.5
        /// Thresholds/NMS knobs. `scale` is overridden with the detector's actual input
        /// size at init — the model, not the config, owns the geometry.
        public var detectorOptions = DetectorDecodeOptions()
        public var roiScale = ROI.scale

        public init() {}
    }

    private let detector: MLModel
    private let landmark: MLModel
    private let config: Config
    private let warp = PixelBufferWarp()
    // Input sizes are read from the models (the actual contract) so the letterbox, the
    // anchor grid, and the box-decode scale can never disagree.
    private let detectorSize: Int
    private let landmarkSize: Int
    private let detectorOptions: DetectorDecodeOptions
    private let anchors: [SIMD2<Double>]
    private var trackedROI: ROIRect?

    public init(detector: MLModel, landmark: MLModel, config: Config = Config()) throws {
        // Validate the I/O contract up front so a stale/mis-exported model is a clear
        // load-time error, not a mid-frame crash.
        detectorSize = try Self.validate(
            detector, name: "detector", outputs: ["box_coords", "box_scores"])
        landmarkSize = try Self.validate(
            landmark, name: "landmark", outputs: ["landmarks", "pose_flag", "world_landmarks"])
        self.detector = detector
        self.landmark = landmark
        self.config = config

        var anchorOptions = AnchorOptions.poseDetection
        anchorOptions.inputW = detectorSize
        anchorOptions.inputH = detectorSize
        anchors = Anchors.generate(anchorOptions)
        var decodeOptions = config.detectorOptions
        decodeOptions.scale = Double(detectorSize)
        detectorOptions = decodeOptions
    }

    /// Load from .mlmodelc (compiled, e.g. app bundle) or .mlpackage (compiled on the
    /// fly — dev/test convenience) URLs. ANE-first compute units by default.
    public convenience init(
        detectorURL: URL, landmarkURL: URL,
        computeUnits: MLComputeUnits = .all, config: Config = Config()
    ) throws {
        let mlConfig = MLModelConfiguration()
        mlConfig.computeUnits = computeUnits
        try self.init(
            detector: try Self.load(detectorURL, configuration: mlConfig),
            landmark: try Self.load(landmarkURL, configuration: mlConfig),
            config: config)
    }

    private static func load(_ url: URL, configuration: MLModelConfiguration) throws -> MLModel {
        let compiled = url.pathExtension == "mlmodelc" ? url : try MLModel.compileModel(at: url)
        return try MLModel(contentsOf: compiled, configuration: configuration)
    }

    /// Check the model exposes the pipeline's I/O contract; returns its square image
    /// input size.
    private static func validate(
        _ model: MLModel, name: String, outputs: [String]
    ) throws -> Int {
        let desc = model.modelDescription
        guard let image = desc.inputDescriptionsByName["image"] else {
            throw PoseMLError.missingModelFeature(
                model: name, feature: "image",
                available: Array(desc.inputDescriptionsByName.keys))
        }
        for output in outputs where desc.outputDescriptionsByName[output] == nil {
            throw PoseMLError.missingModelFeature(
                model: name, feature: output,
                available: Array(desc.outputDescriptionsByName.keys))
        }
        guard let constraint = image.imageConstraint else {
            throw PoseMLError.unsupportedImageInput(model: name, detail: "not an image input")
        }
        guard constraint.pixelsWide == constraint.pixelsHigh else {
            throw PoseMLError.unsupportedImageInput(
                model: name,
                detail: "expected square input, got \(constraint.pixelsWide)x\(constraint.pixelsHigh)")
        }
        return constraint.pixelsWide
    }

    /// Drop the current track (e.g. when the camera or scene changes).
    public func reset() {
        trackedROI = nil
    }

    /// Run one frame. Returns nil when no pose is found (the detector found no person,
    /// or tracking lapsed and the detector comes back next frame).
    public func process(_ frame: CVPixelBuffer) throws -> PoseResult? {
        let width = Double(CVPixelBufferGetWidth(frame))
        let height = Double(CVPixelBufferGetHeight(frame))

        let ranDetector = trackedROI == nil
        guard let roi = try trackedROI ?? detectPerson(frame, imageW: width, imageH: height)
        else { return nil }

        guard let (crop, affine) = warp.extractCrop(frame, rect: roi, outSize: landmarkSize)
        else {
            trackedROI = nil
            return nil
        }
        let out = try landmark.prediction(from: imageInput(crop))
        let poseFlag = LandmarkDecode.posePresence(scalar(out, "pose_flag"))
        guard poseFlag >= config.minTrackingConfidence else {
            // Lost the subject: report the miss and re-run the detector next frame.
            trackedROI = nil
            return nil
        }
        let landmarks = LandmarkDecode.decode(
            raw: floats(out, "landmarks"), affine: affine, imageW: width)
        let world = LandmarkDecode.worldLandmarks(raw: floats(out, "world_landmarks"))

        // Detector-skip tracking: the aux alignment points play the detector keypoints'
        // role (MediaPipe pose_landmarks_to_roi) and seed the next frame's ROI.
        trackedROI = ROI.rectFromAlignmentPoints(
            landmarks.auxXY[0], landmarks.auxXY[1], scale: config.roiScale)

        return PoseResult(
            landmarks: landmarks, worldLandmarks: world, poseFlag: poseFlag, roi: roi,
            ranDetector: ranDetector)
    }

    private func detectPerson(
        _ frame: CVPixelBuffer, imageW: Double, imageH: Double
    ) throws -> ROIRect? {
        guard let (padded, lb) = warp.letterbox(frame, size: detectorSize) else {
            return nil
        }
        let out = try detector.prediction(from: imageInput(padded))
        let detections = DetectorDecode.detect(
            rawBoxes: floats(out, "box_coords"), rawScores: floats(out, "box_scores"),
            anchors: anchors, options: detectorOptions)
        guard let best = detections.first else { return nil }
        // Detector keypoints are normalized to the padded square; un-letterbox them to
        // source-normalized coords before building the ROI.
        return ROI.rectFromKeypoints(
            kp0: lb.toSourceNorm(best.keypoints[0]),
            kp1: lb.toSourceNorm(best.keypoints[1]),
            imageW: imageW, imageH: imageH, scale: config.roiScale)
    }

    private func imageInput(_ buffer: CVPixelBuffer) -> MLFeatureProvider {
        // The "image" input was validated at init; a pixel-buffer feature can't fail.
        try! MLDictionaryFeatureProvider(
            dictionary: ["image": MLFeatureValue(pixelBuffer: buffer)])
    }

    /// Output MLMultiArray for `name` — presence was validated at init.
    private func array(_ provider: MLFeatureProvider, _ name: String) -> MLMultiArray {
        guard let array = provider.featureValue(for: name)?.multiArrayValue else {
            preconditionFailure("validated model output '\(name)' missing at runtime")
        }
        return array
    }

    private func scalar(_ provider: MLFeatureProvider, _ name: String) -> Float {
        array(provider, name)[0].floatValue  // NSNumber subscript is stride-aware
    }

    /// Flatten an output tensor to logically-ordered [Float]. MLShapedArray normalizes
    /// both the dtype (outputs surface as fp16 on ANE builds) and CoreML's padded
    /// strides in one vectorized pass — never read the raw backing buffer directly, and
    /// never fall into per-element NSNumber subscripting on the frame path.
    private func floats(_ provider: MLFeatureProvider, _ name: String) -> [Float] {
        MLShapedArray<Float>(converting: array(provider, name)).scalars
    }
}
