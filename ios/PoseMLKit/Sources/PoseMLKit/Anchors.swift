// SSD anchor grid for the BlazePose detector.
// Swift port of python/poseml/pipeline/anchors.py (itself a faithful port of MediaPipe's
// SsdAnchorsCalculator::GenerateAnchors with the pose_detection options) — keep in sync.
//
// With fixed_anchor_size every anchor is a unit box (w = h = 1), so only the (x, y)
// center matters downstream; that is all we generate. Order is layer -> row -> col ->
// per-cell anchor, matching the detector's output layout. pose_detection yields 2254.

import Foundation

public struct AnchorOptions: Hashable, Sendable {
    public var numLayers: Int = 5
    public var inputW: Int = 224
    public var inputH: Int = 224
    public var anchorOffsetX: Double = 0.5
    public var anchorOffsetY: Double = 0.5
    public var strides: [Int] = [8, 16, 32, 32, 32]
    public var aspectRatios: [Double] = [1.0]
    public var interpolatedScaleAspectRatio: Double = 1.0
    public var reduceBoxesInLowestLayer: Bool = false

    public init() {}

    public static let poseDetection = AnchorOptions()
}

public enum Anchors {
    /// Anchor centers as (x, y) in [0, 1]. Pure function of the options — generate once
    /// and reuse across frames.
    public static func generate(_ opt: AnchorOptions = .poseDetection) -> [SIMD2<Double>] {
        var centers: [SIMD2<Double>] = []
        var layer = 0
        while layer < opt.numLayers {
            let stride = opt.strides[layer]
            let fmH = Int((Double(opt.inputH) / Double(stride)).rounded(.up))
            let fmW = Int((Double(opt.inputW) / Double(stride)).rounded(.up))
            // One inner walk over the merged same-stride layers, mirroring MediaPipe: it
            // both counts the per-cell anchors and advances `layer` past the group.
            var perCell = 0
            while layer < opt.numLayers, opt.strides[layer] == stride {
                if layer == 0, opt.reduceBoxesInLowestLayer {
                    perCell += 3  // {1.0, 2.0, 0.5}
                } else {
                    perCell += opt.aspectRatios.count
                    if opt.interpolatedScaleAspectRatio > 0.0 {
                        perCell += 1  // the extra interpolated-scale anchor
                    }
                }
                layer += 1
            }
            for y in 0..<fmH {
                let yCenter = (Double(y) + opt.anchorOffsetY) / Double(fmH)
                for x in 0..<fmW {
                    let xCenter = (Double(x) + opt.anchorOffsetX) / Double(fmW)
                    centers.append(
                        contentsOf: repeatElement(SIMD2(xCenter, yCenter), count: perCell))
                }
            }
        }
        return centers
    }
}
