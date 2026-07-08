"""Unit tests for the numpy pre/post-processing reference (no model files needed)."""

from __future__ import annotations

import cv2
import numpy as np

from poseml.pipeline.anchors import generate_anchors
from poseml.pipeline.detector import (
    DecodeOptions,
    Detection,
    decode_boxes,
    detect,
    weighted_nms,
)
from poseml.pipeline.roi import (
    crop_affine,
    project_points,
    rect_from_keypoints,
)


def test_anchor_count_and_range() -> None:
    a = generate_anchors()
    assert a.shape == (2254, 2), a.shape
    assert a.dtype == np.float32
    # centers are normalized into the input frame
    assert a.min() >= 0.0 and a.max() <= 1.0


def test_anchor_layout() -> None:
    a = generate_anchors()
    # First layer: stride 8 -> 28x28 cells x 2 anchors = 1568 rows, the two anchors in a
    # cell are duplicated centers, and the very first cell sits at (0.5/28, 0.5/28).
    assert np.allclose(a[0], [0.5 / 28, 0.5 / 28])
    assert np.allclose(a[0], a[1])  # 2 anchors per cell share a center
    # x advances fastest (row-major): 3rd/4th rows are the next column over.
    assert np.allclose(a[2], [1.5 / 28, 0.5 / 28])
    # layer boundaries: 1568 (stride8) + 392 (stride16) + 294 (stride32) = 2254
    assert np.allclose(a[1568], [0.5 / 14, 0.5 / 14])   # first stride-16 anchor
    assert np.allclose(a[1568 + 392], [0.5 / 7, 0.5 / 7])  # first stride-32 anchor


def test_decode_zero_regression_recovers_anchor() -> None:
    # Zero regression -> box centered on the anchor with zero size; kp == anchor center.
    opt = DecodeOptions()
    anchors = np.array([[0.5, 0.5]], dtype=np.float32)
    raw = np.zeros((1, 12), dtype=np.float32)
    boxes, kps = decode_boxes(raw, anchors, opt)
    assert np.allclose(boxes[0], [0.5, 0.5, 0.5, 0.5])
    assert np.allclose(kps[0], 0.5)


def test_decode_scale_and_offset() -> None:
    opt = DecodeOptions(scale=224.0)
    anchors = np.array([[0.25, 0.75]], dtype=np.float32)
    raw = np.zeros((1, 12), dtype=np.float32)
    raw[0, :4] = [22.4, -22.4, 112.0, 112.0]  # dx,dy,w,h in input pixels
    boxes, _ = decode_boxes(raw, anchors, opt)
    cx, cy = 0.25 + 0.1, 0.75 - 0.1  # +-0.1 normalized
    w = h = 0.5
    assert np.allclose(boxes[0], [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def test_weighted_nms_averages_cluster() -> None:
    # Two overlapping boxes -> one detection, score-weighted toward the higher one.
    boxes = np.array([[0, 0, 1, 1], [0.05, 0.05, 1.05, 1.05]], dtype=np.float32)
    scores = np.array([0.9, 0.6], dtype=np.float32)
    kps = np.zeros((2, 4, 2), dtype=np.float32)
    out = weighted_nms(boxes, scores, kps, iou_thresh=0.3)
    assert len(out) == 1
    expected_xmin = (0.0 * 0.9 + 0.05 * 0.6) / 1.5
    assert np.isclose(out[0].box[0], expected_xmin)
    assert out[0].score == float(np.float32(0.9))  # cluster max


def test_weighted_nms_keeps_disjoint() -> None:
    boxes = np.array([[0, 0, 0.2, 0.2], [0.8, 0.8, 1.0, 1.0]], dtype=np.float32)
    scores = np.array([0.7, 0.8], dtype=np.float32)
    kps = np.zeros((2, 4, 2), dtype=np.float32)
    out = weighted_nms(boxes, scores, kps, iou_thresh=0.3)
    assert len(out) == 2
    assert out[0].score == float(np.float32(0.8))  # highest first


def test_detect_thresholds_and_returns_detection() -> None:
    n = 2254
    raw_boxes = np.zeros((1, n, 12), dtype=np.float32)
    raw_scores = np.full((1, n, 1), -50.0, dtype=np.float32)  # ~0 after sigmoid
    raw_scores[0, 100, 0] = 10.0  # one confident anchor
    raw_boxes[0, 100, 2:4] = 40.0  # give it a real size
    out = detect(raw_boxes, raw_scores)
    assert len(out) == 1
    assert isinstance(out[0], Detection)
    assert out[0].score > 0.99


def test_detect_empty_when_all_below_threshold() -> None:
    raw_boxes = np.zeros((1, 2254, 12), dtype=np.float32)
    raw_scores = np.full((1, 2254, 1), -50.0, dtype=np.float32)
    assert detect(raw_boxes, raw_scores) == []


def test_rect_upright_person() -> None:
    # kp0 (hip center) below kp1 (up the body) in image space -> the vector points "up"
    # (negative y). target_angle 90deg means an already-upright person has ~0 rotation.
    kp0 = np.array([0.5, 0.6])
    kp1 = np.array([0.5, 0.4])
    r = rect_from_keypoints(kp0, kp1, image_w=100, image_h=100)
    assert np.isclose(r.cx, 50.0) and np.isclose(r.cy, 60.0)
    assert np.isclose(r.rotation, 0.0, atol=1e-6)
    # box_size = 2 * dist = 2 * 20px = 40; * 1.25 scale = 50
    assert np.isclose(r.size, 50.0)


def test_crop_affine_center_and_roundtrip() -> None:
    kp0 = np.array([0.5, 0.6])
    kp1 = np.array([0.55, 0.35])  # rotated + scaled
    r = rect_from_keypoints(kp0, kp1, image_w=640, image_h=480)
    A = crop_affine(r, out_size=256)
    # crop center maps to the ROI center in image pixels
    center_img = project_points(np.array([128.0, 128.0]), A)
    assert np.allclose(center_img, [r.cx, r.cy], atol=1e-3)
    # forward (crop->image) then inverse (image->crop) is identity
    A_inv = cv2.invertAffineTransform(A)
    pts = np.array([[0.0, 0.0], [256.0, 0.0], [37.0, 211.0], [256.0, 256.0]])
    back = project_points(project_points(pts, A), A_inv)
    assert np.allclose(pts, back, atol=1e-3)


def test_decode_landmarks_unprojects_and_activates() -> None:
    from poseml.pipeline.landmarks import decode_landmarks, pose_presence, world_landmarks

    r = rect_from_keypoints(np.array([0.5, 0.6]), np.array([0.5, 0.4]), 200, 200)
    A = crop_affine(r, out_size=256)  # upright, size 50 -> scale 50/256
    raw = np.zeros((39, 5), dtype=np.float32)
    raw[:, 0] = 128.0  # all landmarks at crop center x
    raw[:, 1] = 128.0  # crop center y
    raw[0, 2] = 64.0   # some depth, in crop pixels
    raw[0, 3] = 10.0   # visible
    raw[0, 4] = -10.0  # not present
    lm = decode_landmarks(raw.reshape(1, 195), A, image_w=200)
    assert lm.image_xy.shape == (33, 2)
    # crop-center landmark -> ROI center (100, 120) in image pixels
    assert np.allclose(lm.image_xy[0], [r.cx, r.cy], atol=1e-3)
    # z: MediaPipe projection = (z/crop) * (rect.size/image_w) = (64/256) * (50/200)
    assert np.isclose(lm.z[0], (64.0 / 256.0) * (r.size / 200.0), atol=1e-6)
    assert lm.visibility[0] > 0.99 and lm.presence[0] < 0.01
    assert lm.aux_xy.shape == (2, 2)
    assert pose_presence(np.array([[0.0]])) == 0.5
    assert world_landmarks(np.zeros((1, 117), dtype=np.float32)).shape == (33, 3)


def test_refine_from_heatmap_moves_toward_peak() -> None:
    from poseml.pipeline.landmarks import refine_from_heatmap

    raw = np.zeros((39, 5), dtype=np.float32)
    raw[:, :2] = -1000.0  # everyone out of heatmap range -> untouched...
    raw[0, 0] = 128.0     # ...except landmark 0, at crop center -> heatmap cell (32, 32)
    raw[0, 1] = 128.0
    hm = np.full((1, 64, 64, 39), -50.0, dtype=np.float32)  # sigmoid ~ 0 everywhere
    hm[0, 33, 34, 0] = 10.0  # confident peak near the landmark's cell (32, 32)
    out = refine_from_heatmap(raw.reshape(1, 195), hm).reshape(39, 5)
    # x/y snap to the peak cell's weighted mean: col 34 -> 34/64*256, row 33 -> 33/64*256
    assert np.isclose(out[0, 0], 34.0 / 64.0 * 256.0, atol=1e-3)
    assert np.isclose(out[0, 1], 33.0 / 64.0 * 256.0, atol=1e-3)
    # z / visibility / presence untouched; out-of-range landmarks untouched
    assert np.allclose(out[0, 2:], raw[0, 2:])
    assert np.allclose(out[1:, :2], -1000.0)


def test_refine_from_heatmap_skips_low_confidence() -> None:
    from poseml.pipeline.landmarks import refine_from_heatmap

    raw = np.zeros((39, 5), dtype=np.float32)
    raw[:, 0] = 100.0
    raw[:, 1] = 60.0
    hm = np.full((1, 64, 64, 39), -50.0, dtype=np.float32)  # peak sigmoid < 0.5 everywhere
    out = refine_from_heatmap(raw.reshape(1, 195), hm)
    assert np.allclose(out, raw.reshape(1, 195))
