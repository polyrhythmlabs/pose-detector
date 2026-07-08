// Small numeric helpers shared across the pipeline decoders.
// Swift port of python/poseml/pipeline/_math.py — keep the two in sync.

import Foundation

/// Overflow-safe logistic. The detector clips logits to +-100 before this is applied;
/// the two-branch form mirrors the numpy reference so both sides evaluate exp only where
/// it cannot overflow (and produce bit-comparable results).
@inlinable
public func sigmoid(_ x: Double) -> Double {
    if x >= 0 {
        return 1.0 / (1.0 + exp(-x))
    }
    let ex = exp(x)
    return ex / (1.0 + ex)
}

/// A 2x3 row-major affine, matching the numpy reference's `[[a, b, c], [d, e, f]]`:
/// `x' = a*x + b*y + c`, `y' = d*x + e*y + f`.
public struct Affine2D: Equatable, Sendable {
    public var a, b, c: Double
    public var d, e, f: Double

    public init(a: Double, b: Double, c: Double, d: Double, e: Double, f: Double) {
        (self.a, self.b, self.c) = (a, b, c)
        (self.d, self.e, self.f) = (d, e, f)
    }

    public func apply(_ p: SIMD2<Double>) -> SIMD2<Double> {
        SIMD2(a * p.x + b * p.y + c, d * p.x + e * p.y + f)
    }

    /// Norm of the first column — the crop->image scale factor of a rotation+scale affine
    /// (rotation-safe, same as the numpy reference's `hypot(affine[0,0], affine[1,0])`).
    public var columnScale: Double { (a * a + d * d).squareRoot() }

    public var inverted: Affine2D {
        let det = a * e - b * d
        let ia = e / det, ib = -b / det
        let id = -d / det, ie = a / det
        return Affine2D(
            a: ia, b: ib, c: -(ia * c + ib * f),
            d: id, e: ie, f: -(id * c + ie * f)
        )
    }

    /// Same mapping as a CGAffineTransform (column-major: x' = a*x + c*y + tx).
    public var cgTransform: CGAffineTransform {
        CGAffineTransform(a: a, b: d, c: b, d: e, tx: c, ty: f)
    }
}
