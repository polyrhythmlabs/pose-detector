// Letterbox geometry: aspect-preserving resize into a centered padded square.
// Swift port of the Letterbox in python/poseml/pipeline/run.py — keep in sync.
// The warp itself is done on the GPU (PixelBufferWarp); this struct owns the geometry —
// including the one and only definition of the dst->src mapping — so the warp and the
// coordinate un-mapping can never disagree.

import Foundation

public struct Letterbox: Equatable, Sendable {
    public let size: Int      // side of the padded square this maps back from
    public let srcW: Int      // source dims are captured here so the un-mapping can't
    public let srcH: Int      // be fed a mismatched pair
    public let scale: Double
    public let padX: Double
    public let padY: Double

    public init(srcW: Int, srcH: Int, size: Int) {
        self.size = size
        self.srcW = srcW
        self.srcH = srcH
        scale = min(Double(size) / Double(srcW), Double(size) / Double(srcH))
        // Integer content size + floor'd pads, exactly like the numpy reference
        // (Python round() is round-half-to-even).
        let nw = Int((Double(srcW) * scale).rounded(.toNearestOrEven))
        let nh = Int((Double(srcH) * scale).rounded(.toNearestOrEven))
        padX = Double((size - nw) / 2)
        padY = Double((size - nh) / 2)
    }

    /// dst square pixel -> src pixel (top-left coords): `x_src = (x_dst - pad) / scale`.
    public var dstToSrcAffine: Affine2D {
        Affine2D(
            a: 1 / scale, b: 0, c: -padX / scale,
            d: 0, e: 1 / scale, f: -padY / scale)
    }

    /// Map a point normalized to the padded square back to source-normalized [0, 1].
    public func toSourceNorm(_ p: SIMD2<Double>) -> SIMD2<Double> {
        let src = dstToSrcAffine.apply(p * Double(size))
        return SIMD2(src.x / Double(srcW), src.y / Double(srcH))
    }
}
