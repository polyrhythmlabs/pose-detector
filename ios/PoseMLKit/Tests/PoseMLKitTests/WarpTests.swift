// Pixel-level checks of the CoreImage warps: color pass-through (no color management),
// black padding, and — via gradients — orientation (a vertical flip or transposed axis
// would blow these tolerances by two orders of magnitude). Exact interpolation is not
// asserted; CoreImage's bilinear filter need not match OpenCV bit-for-bit.

import CoreVideo
import XCTest

@testable import PoseMLKit

final class WarpTests: XCTestCase {
    let warp = PixelBufferWarp()

    func testLetterboxConstantColorAndPadding() throws {
        // 200x100 solid color -> 64px square: content band exact, pad bands black.
        let src = makeBGRABuffer(width: 200, height: 100) { _, _ in (32, 64, 128) }
        let (out, lb) = try XCTUnwrap(warp.letterbox(src, size: 64))
        XCTAssertEqual(CVPixelBufferGetWidth(out), 64)
        XCTAssertEqual(lb.scale, 64.0 / 200.0, accuracy: 1e-12)
        XCTAssertEqual(lb.padY, 16)  // (64 - 32) / 2

        let inside = pixel(out, 32, 32)
        XCTAssertEqual(inside.b, 32)
        XCTAssertEqual(inside.g, 64)
        XCTAssertEqual(inside.r, 128)
        for (x, y) in [(32, 4), (32, 60), (0, 0), (63, 63)] {  // pad region
            let p = pixel(out, x, y)
            XCTAssertLessThanOrEqual(p.b + p.g + p.r, 3, "pad at (\(x),\(y)) not black: \(p)")
        }
    }

    func testLetterboxGradientOrientation() throws {
        // b encodes x, g encodes y. A flip/transpose shows up as ~100+ unit errors.
        let src = makeBGRABuffer(width: 200, height: 100) { x, y in
            (UInt8(x), UInt8(min(2 * y, 255)), 0)
        }
        let (out, lb) = try XCTUnwrap(warp.letterbox(src, size: 64))
        for (dx, dy) in [(10, 30), (32, 20), (50, 44)] {
            // Map dst pixel center back to expected source coords.
            let sx = (Double(dx) + 0.5 - lb.padX) / lb.scale
            let sy = (Double(dy) + 0.5 - lb.padY) / lb.scale
            let p = pixel(out, dx, dy)
            XCTAssertEqual(Double(p.b), sx, accuracy: 6.0, "x gradient at (\(dx),\(dy))")
            XCTAssertEqual(Double(p.g), 2 * sy, accuracy: 12.0, "y gradient at (\(dx),\(dy))")
        }
    }

    func testCropIdentityRegion() throws {
        // Axis-aligned ROI fully inside the source: crop pixels must match the affine's
        // prediction of where they came from.
        let src = makeBGRABuffer(width: 256, height: 256) { x, y in
            (UInt8(x), UInt8(y), 100)
        }
        let rect = ROIRect(cx: 128, cy: 128, size: 128, rotation: 0)
        let (out, affine) = try XCTUnwrap(warp.extractCrop(src, rect: rect, outSize: 64))
        XCTAssertEqual(CVPixelBufferGetWidth(out), 64)
        for (dx, dy) in [(8, 8), (32, 32), (55, 12)] {
            let srcPt = affine.apply(SIMD2(Double(dx) + 0.5, Double(dy) + 0.5))
            let p = pixel(out, dx, dy)
            XCTAssertEqual(Double(p.b), srcPt.x, accuracy: 6.0, "crop x at (\(dx),\(dy))")
            XCTAssertEqual(Double(p.g), srcPt.y, accuracy: 6.0, "crop y at (\(dx),\(dy))")
            XCTAssertEqual(p.r, 100)
        }
    }

    func testCropRotated90Degrees() throws {
        // rotation = +90deg: the crop's x axis should track the source's y axis.
        let src = makeBGRABuffer(width: 256, height: 256) { x, y in
            (UInt8(x), UInt8(y), 0)
        }
        let rect = ROIRect(cx: 128, cy: 128, size: 128, rotation: .pi / 2)
        let (out, affine) = try XCTUnwrap(warp.extractCrop(src, rect: rect, outSize: 64))
        for (dx, dy) in [(16, 16), (32, 40), (48, 24)] {
            let srcPt = affine.apply(SIMD2(Double(dx) + 0.5, Double(dy) + 0.5))
            let p = pixel(out, dx, dy)
            XCTAssertEqual(Double(p.b), srcPt.x, accuracy: 6.0, "rot crop x at (\(dx),\(dy))")
            XCTAssertEqual(Double(p.g), srcPt.y, accuracy: 6.0, "rot crop y at (\(dx),\(dy))")
        }
    }

    func testCropOutOfBoundsIsBlack() throws {
        let src = makeBGRABuffer(width: 100, height: 100) { _, _ in (255, 255, 255) }
        // ROI centered at the origin: most of the crop falls outside the source.
        let rect = ROIRect(cx: 0, cy: 0, size: 200, rotation: 0)
        let (out, _) = try XCTUnwrap(warp.extractCrop(src, rect: rect, outSize: 64))
        let p = pixel(out, 8, 8)  // top-left quadrant maps to negative source coords
        XCTAssertLessThanOrEqual(p.b + p.g + p.r, 3, "out-of-bounds not black: \(p)")
    }
}
