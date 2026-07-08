// CVPixelBuffer -> model-input CVPixelBuffer warps (letterbox + rotated ROI crop).
// GPU path via CoreImage with color management disabled: raw pixel values pass straight
// through (the models bake their own normalization into the graph), and no per-pixel CPU
// work happens on the frame path. Geometry comes from the fixture-tested Letterbox / ROI
// math, so the warp and the coordinate un-mapping can never disagree.

import CoreImage
import CoreVideo
import Foundation

public final class PixelBufferWarp {
    private let context: CIContext
    private var pools: [Int: CVPixelBufferPool] = [:]
    private var blackBackgrounds: [Int: CIImage] = [:]

    public init() {
        // NSNull working/output spaces = no color matching; the buffer bytes we render
        // are the bytes the models see.
        context = CIContext(options: [
            .workingColorSpace: NSNull(),
            .outputColorSpace: NSNull(),
            .cacheIntermediates: false,
        ])
    }

    /// Aspect-preserving resize into a centered `size`x`size` square (black pad).
    public func letterbox(_ src: CVPixelBuffer, size: Int) -> (CVPixelBuffer, Letterbox)? {
        let lb = Letterbox(
            srcW: CVPixelBufferGetWidth(src), srcH: CVPixelBufferGetHeight(src), size: size)
        guard let out = warp(src, dstToSrc: lb.dstToSrcAffine, outSize: size) else { return nil }
        return (out, lb)
    }

    /// Warp the rotated square ROI into an `outSize` crop. Returns the crop and the
    /// crop->image affine used to un-project landmarks.
    public func extractCrop(
        _ src: CVPixelBuffer, rect: ROIRect, outSize: Int
    ) -> (CVPixelBuffer, Affine2D)? {
        let affine = ROI.cropAffine(rect, outSize: Double(outSize))
        guard let out = warp(src, dstToSrc: affine, outSize: outSize) else { return nil }
        return (out, affine)
    }

    /// Core warp: `dstToSrc` maps dst pixels -> src pixels in top-left coordinates
    /// (the numpy reference's convention). CoreImage is bottom-left, so conjugate the
    /// src->dst inverse with a vertical flip on each side. Out-of-source pixels land on
    /// black (MediaPipe's constant border).
    private func warp(_ src: CVPixelBuffer, dstToSrc: Affine2D, outSize: Int) -> CVPixelBuffer? {
        let srcH = Double(CVPixelBufferGetHeight(src))
        let image = CIImage(cvPixelBuffer: src)
        let srcToDst = compose(
            flip(Double(outSize)), compose(dstToSrc.inverted, flip(srcH)))
        let outRect = CGRect(x: 0, y: 0, width: outSize, height: outSize)
        let result = image
            .transformed(by: srcToDst.cgTransform)
            .composited(over: blackBackground(outSize, outRect))
            .cropped(to: outRect)

        guard let out = makeBuffer(size: outSize) else { return nil }
        context.render(result, to: out, bounds: outRect, colorSpace: nil)
        return out
    }

    private func blackBackground(_ outSize: Int, _ outRect: CGRect) -> CIImage {
        if let cached = blackBackgrounds[outSize] { return cached }
        let bg = CIImage(color: .black).cropped(to: outRect)
        blackBackgrounds[outSize] = bg
        return bg
    }

    /// Top-left <-> bottom-left conversion for a canvas of the given height.
    private func flip(_ height: Double) -> Affine2D {
        Affine2D(a: 1, b: 0, c: 0, d: 0, e: -1, f: height)
    }

    /// (lhs o rhs): apply rhs first, then lhs.
    private func compose(_ lhs: Affine2D, _ rhs: Affine2D) -> Affine2D {
        Affine2D(
            a: lhs.a * rhs.a + lhs.b * rhs.d,
            b: lhs.a * rhs.b + lhs.b * rhs.e,
            c: lhs.a * rhs.c + lhs.b * rhs.f + lhs.c,
            d: lhs.d * rhs.a + lhs.e * rhs.d,
            e: lhs.d * rhs.b + lhs.e * rhs.e,
            f: lhs.d * rhs.c + lhs.e * rhs.f + lhs.f)
    }

    private func makeBuffer(size: Int) -> CVPixelBuffer? {
        if pools[size] == nil {
            let attrs: [CFString: Any] = [
                kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey: size,
                kCVPixelBufferHeightKey: size,
                kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
                kCVPixelBufferMetalCompatibilityKey: true,
            ]
            var pool: CVPixelBufferPool?
            CVPixelBufferPoolCreate(nil, nil, attrs as CFDictionary, &pool)
            pools[size] = pool
        }
        guard let pool = pools[size] else { return nil }
        var buffer: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer)
        return buffer
    }
}
