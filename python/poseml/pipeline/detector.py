"""Decode the pose detector's raw tensors into pose detections.

Port of MediaPipe's ``TensorsToDetectionsCalculator`` + ``NonMaxSuppressionCalculator``
for pose_detection. The Core ML model emits two tensors (see io_contract):
  * ``box_coords``  ``[1, 2254, 12]`` — per-anchor regressions:
        [0:4]  = box (dx, dy, w, h)        (reverse_output_order=True -> x,y,w,h)
        [4:12] = 4 keypoints * (dx, dy)     (kp0 = mid-hip center, kp1 = full-body scale pt)
  * ``box_scores`` ``[1, 2254, 1]`` — per-anchor logits.

Options (MediaPipe pose_detection ``TensorsToDetectionsCalculatorOptions``):
  num_keypoints=4, x/y/w/h_scale=224, sigmoid_score=True, score_clipping_thresh=100,
  min_score_thresh=0.5, reverse_output_order=True.

Coordinates come out **normalized** to the detector's input frame ([0, 1]); the caller
maps them to the original image. Weighted NMS (MediaPipe's default) averages the members
of each cluster by score rather than just keeping the top box.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from poseml.pipeline._math import sigmoid
from poseml.pipeline.anchors import POSE_DETECTION, generate_anchors


@dataclass
class Detection:
    box: np.ndarray        # (4,) xmin, ymin, xmax, ymax  (normalized)
    score: float
    keypoints: np.ndarray  # (num_keypoints, 2) normalized (x, y)


@dataclass(frozen=True)
class DecodeOptions:
    num_keypoints: int = 4
    # x/y/w/h_scale are all the detector input size — derived from the anchor config so
    # the letterbox, anchor grid, and decode can't disagree.
    scale: float = float(POSE_DETECTION.input_w)
    score_clip: float = 100.0
    min_score: float = 0.5
    min_suppression_iou: float = 0.3


def decode_boxes(raw_boxes: np.ndarray, anchors: np.ndarray, opt: DecodeOptions):
    """Vectorized decode. raw_boxes: (N, 12), anchors: (N, 2). Returns (boxes, keypoints)."""
    ax, ay = anchors[:, 0], anchors[:, 1]  # unit anchors (w=h=1), so no size term
    x_center = raw_boxes[:, 0] / opt.scale + ax
    y_center = raw_boxes[:, 1] / opt.scale + ay
    w = raw_boxes[:, 2] / opt.scale
    h = raw_boxes[:, 3] / opt.scale
    boxes = np.stack(
        [x_center - w / 2, y_center - h / 2, x_center + w / 2, y_center + h / 2], axis=-1
    )
    kp = raw_boxes[:, 4:4 + 2 * opt.num_keypoints].reshape(-1, opt.num_keypoints, 2)
    kp_x = kp[:, :, 0] / opt.scale + ax[:, None]
    kp_y = kp[:, :, 1] / opt.scale + ay[:, None]
    keypoints = np.stack([kp_x, kp_y], axis=-1)
    return boxes, keypoints


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one box (4,) against many (M, 4), all as xmin,ymin,xmax,ymax."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-9)


def weighted_nms(
    boxes: np.ndarray, scores: np.ndarray, keypoints: np.ndarray, iou_thresh: float
) -> list[Detection]:
    """MediaPipe weighted NMS: each kept detection is the score-weighted mean of its cluster."""
    order = np.argsort(-scores)
    out: list[Detection] = []
    while order.size:
        i = order[0]
        rest = order[1:]
        ious = _iou(boxes[i], boxes[rest])
        members = np.concatenate([[i], rest[ious > iou_thresh]])
        w = scores[members]
        wsum = w.sum()
        box = (boxes[members] * w[:, None]).sum(0) / wsum
        kps = (keypoints[members] * w[:, None, None]).sum(0) / wsum
        out.append(Detection(box=box, score=float(scores[i]), keypoints=kps))
        order = rest[ious <= iou_thresh]
    return out


def detect(
    raw_boxes: np.ndarray,
    raw_scores: np.ndarray,
    anchors: np.ndarray | None = None,
    opt: DecodeOptions = DecodeOptions(),
) -> list[Detection]:
    """Full detector post-process: decode -> sigmoid+threshold -> weighted NMS.

    raw_boxes/raw_scores may carry the leading batch dim ([1, N, ...]); it's squeezed.
    `anchors` defaults to the pose_detection grid; pass `generate_anchors(custom_opt)`
    for anything else. Returns detections sorted by score (highest first).
    """
    raw_boxes = np.asarray(raw_boxes, dtype=np.float32).reshape(-1, 4 + 2 * opt.num_keypoints)
    scores = sigmoid(np.clip(np.asarray(raw_scores, dtype=np.float32).reshape(-1),
                             -opt.score_clip, opt.score_clip))
    if anchors is None:
        anchors = generate_anchors()

    keep = scores >= opt.min_score
    if not keep.any():
        return []
    boxes, keypoints = decode_boxes(raw_boxes[keep], anchors[keep], opt)
    return weighted_nms(boxes, scores[keep], keypoints, opt.min_suppression_iou)
