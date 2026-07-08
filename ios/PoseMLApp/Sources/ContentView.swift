import AVFoundation
import SwiftUI

struct ContentView: View {
    @StateObject private var model = PoseViewModel()

    var body: some View {
        ZStack {
            CameraPreview(session: model.camera.session)
                .ignoresSafeArea()
            if let overlay = model.overlay {
                PoseOverlayView(overlay: overlay)
                    .ignoresSafeArea()
            }
            VStack {
                if let overlay = model.overlay {
                    statsHUD(overlay)
                }
                if let message = model.statusMessage {
                    Text(message)
                        .font(.callout)
                        .padding(10)
                        .background(.red.opacity(0.8), in: RoundedRectangle(cornerRadius: 8))
                        .foregroundStyle(.white)
                }
                Spacer()
            }
            .padding(.top, 8)
        }
        .task { await model.start() }
        .onDisappear { model.stop() }
    }

    private func statsHUD(_ overlay: OverlayState) -> some View {
        HStack(spacing: 12) {
            Text(String(format: "%.1f ms", overlay.latencyMs))
            Text(String(format: "%.0f fps", overlay.fps))
            Text(String(format: "pose %.2f", overlay.poseFlag))
            // Green dot = tracking fast path (landmark model only); orange = detector ran.
            Circle()
                .fill(overlay.ranDetector ? .orange : .green)
                .frame(width: 10, height: 10)
        }
        .font(.system(.footnote, design: .monospaced))
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(.black.opacity(0.6), in: Capsule())
        .foregroundStyle(.white)
    }
}

/// AVCaptureVideoPreviewLayer wrapper; aspect-fill to match the overlay's mapping.
struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}
}
