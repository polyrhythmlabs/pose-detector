// Decode the pose detector's raw tensors into pose detections.
// Swift port of python/poseml/pipeline/detector.py (MediaPipe TensorsToDetections +
// weighted NonMaxSuppression for pose_detection) — keep in sync.
//
// The Core ML model emits `box_coords [1, 2254, 12]` (per-anchor regressions: box
// x,y,w,h then 4 keypoints * (dx, dy); kp0 = mid-hip center, kp1 = full-body scale
// point) and `box_scores [1, 2254, 1]` (logits). Coordinates come out normalized to the
// detector's input frame; the caller maps them back to the source image.

import Foundation

public struct Detection: Sendable {
    /// xmin, ymin, xmax, ymax — normalized to the detector input frame.
    public var box: SIMD4<Double>
    public var score: Double
    /// Normalized (x, y), `numKeypoints` of them.
    public var keypoints: [SIMD2<Double>]
}

public struct DetectorDecodeOptions: Sendable {
    public var numKeypoints: Int = 4
    // x/y/w/h_scale are all the detector input size — defaulted from the anchor config
    // so the grid and the decode can't disagree.
    public var scale: Double = Double(AnchorOptions.poseDetection.inputW)
    public var scoreClip: Double = 100.0
    public var minScore: Double = 0.5
    public var minSuppressionIoU: Double = 0.3

    public init() {}
}

public enum DetectorDecode {
    /// Array convenience over the buffer-pointer implementation below.
    public static func detect(
        rawBoxes: [Float],
        rawScores: [Float],
        anchors: [SIMD2<Double>],
        options opt: DetectorDecodeOptions = DetectorDecodeOptions()
    ) -> [Detection] {
        rawBoxes.withUnsafeBufferPointer { boxes in
            rawScores.withUnsafeBufferPointer { scores in
                detect(rawBoxes: boxes, rawScores: scores, anchors: anchors, options: opt)
            }
        }
    }

    /// Full detector post-process: decode -> sigmoid+threshold -> weighted NMS.
    /// `rawBoxes` is N*12 row-major floats, `rawScores` N logits, `anchors` the N unit
    /// anchor centers. Takes buffer pointers so the per-frame caller can decode straight
    /// out of the model's output tensor without copying it. Returns detections sorted by
    /// score (highest first).
    public static func detect(
        rawBoxes: UnsafeBufferPointer<Float>,
        rawScores: UnsafeBufferPointer<Float>,
        anchors: [SIMD2<Double>],
        options opt: DetectorDecodeOptions = DetectorDecodeOptions()
    ) -> [Detection] {
        let stride = 4 + 2 * opt.numKeypoints
        precondition(rawBoxes.count == anchors.count * stride, "box tensor size mismatch")
        precondition(rawScores.count == anchors.count, "score tensor size mismatch")

        // Sigmoid is monotonic, so nearly all anchors can be rejected on the raw logit
        // and the exp runs only for the handful that survive.
        let logitThreshold =
            opt.minScore > 0 ? log(opt.minScore / (1 - opt.minScore)) : -.infinity

        var boxes: [SIMD4<Double>] = []
        var scores: [Double] = []
        var keypoints: [[SIMD2<Double>]] = []
        for i in 0..<anchors.count {
            guard Double(rawScores[i]) >= logitThreshold else { continue }
            let score = sigmoid(min(max(Double(rawScores[i]), -opt.scoreClip), opt.scoreClip))
            guard score >= opt.minScore else { continue }
            let r = i * stride
            let ax = anchors[i].x, ay = anchors[i].y
            // reverse_output_order=True -> x, y, w, h; unit anchors, so no size term.
            let xCenter = Double(rawBoxes[r]) / opt.scale + ax
            let yCenter = Double(rawBoxes[r + 1]) / opt.scale + ay
            let w = Double(rawBoxes[r + 2]) / opt.scale
            let h = Double(rawBoxes[r + 3]) / opt.scale
            boxes.append(SIMD4(xCenter - w / 2, yCenter - h / 2, xCenter + w / 2, yCenter + h / 2))
            scores.append(score)
            var kps: [SIMD2<Double>] = []
            for k in 0..<opt.numKeypoints {
                kps.append(SIMD2(
                    Double(rawBoxes[r + 4 + 2 * k]) / opt.scale + ax,
                    Double(rawBoxes[r + 4 + 2 * k + 1]) / opt.scale + ay))
            }
            keypoints.append(kps)
        }
        return weightedNMS(
            boxes: boxes, scores: scores, keypoints: keypoints,
            iouThreshold: opt.minSuppressionIoU)
    }

    static func iou(_ a: SIMD4<Double>, _ b: SIMD4<Double>) -> Double {
        let x1 = max(a.x, b.x), y1 = max(a.y, b.y)
        let x2 = min(a.z, b.z), y2 = min(a.w, b.w)
        let inter = max(x2 - x1, 0) * max(y2 - y1, 0)
        let areaA = (a.z - a.x) * (a.w - a.y)
        let areaB = (b.z - b.x) * (b.w - b.y)
        return inter / (areaA + areaB - inter + 1e-9)
    }

    /// MediaPipe weighted NMS: each kept detection is the score-weighted mean of its
    /// overlap cluster (not just the top box).
    static func weightedNMS(
        boxes: [SIMD4<Double>],
        scores: [Double],
        keypoints: [[SIMD2<Double>]],
        iouThreshold: Double
    ) -> [Detection] {
        var order = boxes.indices.sorted { scores[$0] > scores[$1] }
        var out: [Detection] = []
        while let top = order.first {
            var members = [top]
            var remaining: [Int] = []
            for j in order.dropFirst() {
                if iou(boxes[top], boxes[j]) > iouThreshold {
                    members.append(j)
                } else {
                    remaining.append(j)
                }
            }
            let wsum = members.reduce(0.0) { $0 + scores[$1] }
            var box = SIMD4<Double>()
            var kps = [SIMD2<Double>](repeating: .zero, count: keypoints[top].count)
            for m in members {
                box += boxes[m] * scores[m]
                for k in kps.indices { kps[k] += keypoints[m][k] * scores[m] }
            }
            box /= wsum
            for k in kps.indices { kps[k] /= wsum }
            out.append(Detection(box: box, score: scores[top], keypoints: kps))
            order = remaining
        }
        return out
    }
}
