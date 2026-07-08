// Skeleton overlay: draws the 33-landmark pose over the camera preview with the same
// aspect-fill mapping the preview layer uses, so dots land on the body.

import PoseMLKit
import SwiftUI

struct PoseOverlayView: View {
    let overlay: OverlayState
    var visibilityThreshold = 0.5

    var body: some View {
        Canvas { context, size in
            // Aspect-fill mapping frame pixels -> view points (matches the preview
            // layer's .resizeAspectFill).
            let frame = overlay.frameSize
            guard frame.width > 0, frame.height > 0 else { return }
            let scale = max(size.width / frame.width, size.height / frame.height)
            let offsetX = (size.width - frame.width * scale) / 2
            let offsetY = (size.height - frame.height * scale) / 2
            func map(_ p: CGPoint) -> CGPoint {
                CGPoint(x: p.x * scale + offsetX, y: p.y * scale + offsetY)
            }

            var bones = Path()
            for (a, b) in PoseSkeleton.connections
            where overlay.visibility[a] >= visibilityThreshold
                && overlay.visibility[b] >= visibilityThreshold
            {
                bones.move(to: map(overlay.points[a]))
                bones.addLine(to: map(overlay.points[b]))
            }
            context.stroke(bones, with: .color(.green), lineWidth: 3)

            for (i, point) in overlay.points.enumerated()
            where overlay.visibility[i] >= visibilityThreshold {
                let p = map(point)
                context.fill(
                    Path(ellipseIn: CGRect(x: p.x - 4, y: p.y - 4, width: 8, height: 8)),
                    with: .color(.red))
            }
        }
        .allowsHitTesting(false)
    }
}
