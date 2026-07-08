"""Decode the landmark model's raw output into an image-space pose.

Port of MediaPipe's ``RefineLandmarksFromHeatmapCalculator`` + ``TensorsToLandmarksCalculator``
+ ``LandmarkProjectionCalculator`` for pose_landmark. The Core ML model emits (see
io_contract / to_coreml naming):
  * ``landmarks``       ``[1, 195]`` -> 39 x (x, y, z, visibility, presence)
  * ``pose_flag``       ``[1, 1]``   -> overall pose-presence logit
  * ``world_landmarks`` ``[1, 117]`` -> 39 x metric (x, y, z), camera-centered
  * ``heatmap``         ``[1, 64, 64, 39]`` (only with ``--all-outputs``) -> refines x/y

The 39 = **33 body landmarks + 6 auxiliary**. Raw ``x, y`` are in crop-pixel space
([0, 256]); ``z`` is depth in the same units. Following MediaPipe, the final ``z`` is
projected like the x-axis: scaled by the ROI's width as a fraction of the image width
(``LandmarkProjectionCalculator``: ``new_z = z * rect.width()``), so it is expressed in
image-width-normalized units — comparable across frames as the tracking ROI changes size.
visibility/presence are logits -> sigmoid.

Landmarks 33 and 34 are the auxiliary alignment points (hip center + full-body scale point),
the landmark-space analogue of the detector's kp0/kp1 — used to derive the *next* frame's ROI
so tracking can skip the detector.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from poseml.pipeline._math import sigmoid
from poseml.pipeline.roi import project_points

NUM_LANDMARKS = 39
NUM_BODY = 33
AUX_CENTER = 33  # hip center
AUX_SCALE = 34   # full-body scale point


@dataclass
class PoseLandmarks:
    image_xy: np.ndarray    # (33, 2) landmarks in original-image pixels
    z: np.ndarray           # (33,) relative depth, image-width-normalized (smaller = closer)
    visibility: np.ndarray  # (33,) in [0, 1]
    presence: np.ndarray    # (33,) in [0, 1]
    aux_xy: np.ndarray      # (2, 2) auxiliary alignment points in image pixels (center, scale)


def refine_from_heatmap(
    raw: np.ndarray,
    heatmap: np.ndarray,
    *,
    kernel_size: int = 7,
    min_confidence: float = 0.5,
    crop_size: int = 256,
) -> np.ndarray:
    """Port of ``RefineLandmarksFromHeatmapCalculator`` (pose graph: kernel_size=7).

    Replaces each landmark's x/y with the confidence-weighted mean of the heatmap cells in a
    ``kernel_size`` window around it (weights = sigmoid of the raw heatmap), unless the
    window's peak confidence is below ``min_confidence``. Runs on the raw ``landmarks``
    tensor *before* projection; returns a refined copy (crop-pixel coords, same shape).
    """
    lm = np.asarray(raw, dtype=np.float32).reshape(NUM_LANDMARKS, 5).copy()
    hm = np.asarray(heatmap, dtype=np.float32)
    hm = hm.reshape(hm.shape[-3], hm.shape[-2], hm.shape[-1])  # squeeze batch -> [H, W, 39]
    hm_h, hm_w = hm.shape[0], hm.shape[1]
    offset = (kernel_size - 1) // 2

    for i in range(NUM_LANDMARKS):
        center_col = int(lm[i, 0] / crop_size * hm_w)
        center_row = int(lm[i, 1] / crop_size * hm_h)
        if not (0 <= center_col < hm_w and 0 <= center_row < hm_h):
            continue
        r0, r1 = max(0, center_row - offset), min(hm_h, center_row + offset + 1)
        c0, c1 = max(0, center_col - offset), min(hm_w, center_col + offset + 1)
        conf = sigmoid(hm[r0:r1, c0:c1, i])
        total = conf.sum()
        if conf.max() < min_confidence or total <= 0:
            continue
        cols = np.arange(c0, c1, dtype=np.float64)
        rows = np.arange(r0, r1, dtype=np.float64)
        lm[i, 0] = (conf * cols[None, :]).sum() / total / hm_w * crop_size
        lm[i, 1] = (conf * rows[:, None]).sum() / total / hm_h * crop_size
    return lm.reshape(np.asarray(raw).shape)


def decode_landmarks(raw: np.ndarray, affine: np.ndarray, image_w: int) -> PoseLandmarks:
    """raw ``landmarks`` tensor + the crop->image affine -> image-space PoseLandmarks.

    ``image_w`` is the original image width, used to express z in image-width-normalized
    units (MediaPipe's convention: z scales with the ROI like the x-axis does).
    """
    lm = np.asarray(raw, dtype=np.float32).reshape(NUM_LANDMARKS, 5)
    image_xy = project_points(lm[:, :2], affine)  # crop pixels -> image pixels
    # crop->image scale from the affine (rotation-safe: column norm), i.e. rect.size/crop_size.
    s = float(np.hypot(affine[0, 0], affine[1, 0]))
    z = lm[:, 2] * s / image_w  # == (z/crop) * (rect.size/image_w), MediaPipe's projection
    vis = sigmoid(lm[:, 3])
    pres = sigmoid(lm[:, 4])
    aux = image_xy[[AUX_CENTER, AUX_SCALE]]
    return PoseLandmarks(
        image_xy=image_xy[:NUM_BODY],
        z=z[:NUM_BODY],
        visibility=vis[:NUM_BODY],
        presence=pres[:NUM_BODY],
        aux_xy=aux,
    )


def pose_presence(raw_flag: np.ndarray) -> float:
    """Sigmoid of the ``pose_flag`` output; below ~0.5 means re-run the detector."""
    return float(sigmoid(np.asarray(raw_flag, dtype=np.float32).reshape(-1))[0])


def world_landmarks(raw: np.ndarray) -> np.ndarray:
    """raw ``world_landmarks`` tensor -> (33, 3) metric coordinates (camera-centered)."""
    return np.asarray(raw, dtype=np.float32).reshape(NUM_LANDMARKS, 3)[:NUM_BODY]
