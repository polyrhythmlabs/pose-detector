// Detection keypoints -> rotated square crop for the landmark model (and its inverse).
// Swift port of python/poseml/pipeline/roi.py (MediaPipe AlignmentPointsRects +
// RectTransformation from pose_detection_to_roi) — keep in sync.
//
// p0 = mid-hip center -> ROI center + start of the rotation vector; p1 = full-body scale
// point -> ROI size + end of the rotation vector. The same rect math also serves the
// tracking loop, seeded from the landmark model's auxiliary points 33/34.

import Foundation

/// Rotated square Region-of-Interest in image-pixel space.
public struct ROIRect: Equatable, Sendable {
    public var cx: Double        // center x in image pixels
    public var cy: Double        // center y in image pixels
    public var size: Double      // side length in image pixels (square)
    public var rotation: Double  // radians

    public init(cx: Double, cy: Double, size: Double, rotation: Double) {
        (self.cx, self.cy, self.size, self.rotation) = (cx, cy, size, rotation)
    }
}

public enum ROI {
    public static let targetAngle = Double.pi / 2  // 90 degrees
    /// MediaPipe pose RectTransformation scale — the value to revisit if crops clip.
    public static let scale = 1.25

    /// Wrap to [-pi, pi), matching Python's `(a + pi) % (2*pi) - pi`.
    static func normalizeAngle(_ a: Double) -> Double {
        var r = (a + .pi).truncatingRemainder(dividingBy: 2 * .pi)
        if r < 0 { r += 2 * .pi }
        return r - .pi
    }

    /// Rotated square ROI from two alignment points in **image pixels**.
    public static func rectFromAlignmentPoints(
        _ p0: SIMD2<Double>, _ p1: SIMD2<Double>, scale: Double = ROI.scale
    ) -> ROIRect {
        let boxSize = 2.0 * ((p1.x - p0.x) * (p1.x - p0.x) + (p1.y - p0.y) * (p1.y - p0.y))
            .squareRoot()
        let rotation = normalizeAngle(targetAngle - atan2(-(p1.y - p0.y), p1.x - p0.x))
        return ROIRect(cx: p0.x, cy: p0.y, size: boxSize * scale, rotation: rotation)
    }

    /// Same, from the detector's **normalized** ([0,1]) keypoints.
    public static func rectFromKeypoints(
        kp0: SIMD2<Double>, kp1: SIMD2<Double>,
        imageW: Double, imageH: Double, scale: Double = ROI.scale
    ) -> ROIRect {
        rectFromAlignmentPoints(
            SIMD2(kp0.x * imageW, kp0.y * imageH),
            SIMD2(kp1.x * imageW, kp1.y * imageH),
            scale: scale)
    }

    /// 2x3 affine mapping **crop-pixel (x, y) in [0, outSize] -> image-pixel**.
    /// A crop pixel is placed by: recenter to the crop middle, scale to the ROI side,
    /// rotate by the ROI angle, translate to the ROI center. The same matrix un-projects
    /// landmarks; `.inverted` gives image -> crop for warping.
    public static func cropAffine(_ rect: ROIRect, outSize: Double) -> Affine2D {
        let s = rect.size / outSize
        let cosR = cos(rect.rotation), sinR = sin(rect.rotation)
        let half = outSize / 2.0
        // [X;Y] = R*s*([x;y] - half) + [cx;cy]
        let a = s * cosR, b = -s * sinR
        let d = s * sinR, e = s * cosR
        return Affine2D(
            a: a, b: b, c: rect.cx - a * half - b * half,
            d: d, e: e, f: rect.cy - d * half - e * half)
    }
}
