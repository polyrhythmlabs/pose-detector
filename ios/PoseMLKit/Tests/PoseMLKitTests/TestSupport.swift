// Shared pixel-buffer helpers for the test suite.

import CoreVideo

/// BGRA CVPixelBuffer filled per-pixel by `fill(x, y) -> (b, g, r)`.
func makeBGRABuffer(
    width: Int, height: Int, fill: (Int, Int) -> (b: UInt8, g: UInt8, r: UInt8)
) -> CVPixelBuffer {
    var buffer: CVPixelBuffer?
    CVPixelBufferCreate(
        nil, width, height, kCVPixelFormatType_32BGRA,
        [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary, &buffer)
    let pb = buffer!
    CVPixelBufferLockBaseAddress(pb, [])
    let base = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
    let stride = CVPixelBufferGetBytesPerRow(pb)
    for y in 0..<height {
        for x in 0..<width {
            let (b, g, r) = fill(x, y)
            let p = base + y * stride + x * 4
            p[0] = b
            p[1] = g
            p[2] = r
            p[3] = 255
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, [])
    return pb
}

func pixel(_ pb: CVPixelBuffer, _ x: Int, _ y: Int) -> (b: Int, g: Int, r: Int) {
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    let base = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
    let p = base + y * CVPixelBufferGetBytesPerRow(pb) + x * 4
    return (Int(p[0]), Int(p[1]), Int(p[2]))
}
