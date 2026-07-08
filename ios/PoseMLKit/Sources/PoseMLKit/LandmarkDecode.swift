// Decode the landmark model's raw output into an image-space pose.
// Swift port of python/poseml/pipeline/landmarks.py (MediaPipe TensorsToLandmarks +
// LandmarkProjection for pose_landmark) — keep in sync.
//
// The Core ML model emits `landmarks [1, 195]` (39 x (x, y, z, visibility, presence),
// x/y/z in crop-pixel space), `pose_flag [1, 1]` and `world_landmarks [1, 117]`.
// 39 = 33 body landmarks + 6 auxiliary; aux points 33/34 are the alignment points
// (hip center + full-body scale point) that seed the next frame's tracking ROI.
// The heatmap refinement head is pruned from the shipping model (documented latency
// trade-off in PLAN.md), so no RefineLandmarksFromHeatmap port here.

import Foundation

public struct PoseLandmarks: Sendable {
    /// 33 body landmarks in original-image pixels.
    public var imageXY: [SIMD2<Double>]
    /// Relative depth per landmark, image-width-normalized (smaller = closer).
    public var z: [Double]
    /// Visibility in [0, 1] per landmark.
    public var visibility: [Double]
    /// Presence in [0, 1] per landmark.
    public var presence: [Double]
    /// Auxiliary alignment points (hip center, full-body scale point) in image pixels —
    /// the seeds for the next frame's tracking ROI.
    public var auxXY: [SIMD2<Double>]
}

public enum LandmarkDecode {
    public static let numLandmarks = 39
    public static let numBody = 33
    public static let auxCenter = 33  // hip center
    public static let auxScale = 34   // full-body scale point

    /// Raw `landmarks` tensor (195 floats) + the crop->image affine -> image-space pose.
    /// `imageW` expresses z in image-width-normalized units (MediaPipe's convention:
    /// z scales with the ROI like the x-axis does). The crop size is not needed: the
    /// affine already carries the crop->image scale.
    public static func decode(raw: [Float], affine: Affine2D, imageW: Double) -> PoseLandmarks {
        precondition(raw.count == numLandmarks * 5, "landmark tensor size mismatch")
        // crop->image scale from the affine (rotation-safe), i.e. rect.size / cropSize.
        let s = affine.columnScale
        var imageXY: [SIMD2<Double>] = []
        var z: [Double] = [], vis: [Double] = [], pres: [Double] = []
        for i in 0..<numLandmarks {
            let r = i * 5
            imageXY.append(affine.apply(SIMD2(Double(raw[r]), Double(raw[r + 1]))))
            if i < numBody {
                z.append(Double(raw[r + 2]) * s / imageW)
                vis.append(sigmoid(Double(raw[r + 3])))
                pres.append(sigmoid(Double(raw[r + 4])))
            }
        }
        return PoseLandmarks(
            imageXY: Array(imageXY[0..<numBody]), z: z, visibility: vis, presence: pres,
            auxXY: [imageXY[auxCenter], imageXY[auxScale]])
    }

    /// Sigmoid of the `pose_flag` output; below ~0.5 means re-run the detector.
    public static func posePresence(_ logit: Float) -> Double {
        sigmoid(Double(logit))
    }

    /// Raw `world_landmarks` tensor (117 floats) -> 33 metric (x, y, z), camera-centered.
    public static func worldLandmarks(raw: [Float]) -> [SIMD3<Double>] {
        precondition(raw.count == numLandmarks * 3, "world tensor size mismatch")
        return (0..<numBody).map { i in
            SIMD3(Double(raw[i * 3]), Double(raw[i * 3 + 1]), Double(raw[i * 3 + 2]))
        }
    }
}

/// The MediaPipe BlazePose 33-landmark skeleton — knowledge about the model's output
/// layout, owned by the kit so renderers don't each re-copy 35 index pairs.
/// (Mirror of POSE_CONNECTIONS in python/poseml/pipeline/run.py — keep in sync.)
public enum PoseSkeleton {
    /// Edges as (from, to) indices into `PoseLandmarks.imageXY`.
    public static let connections: [(Int, Int)] = [
        (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
        (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
        (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
        (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
        (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
    ]
}
