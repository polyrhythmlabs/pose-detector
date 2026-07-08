"""Detection keypoints -> rotated square crop for the landmark model (and its inverse).

Port of MediaPipe's ``AlignmentPointsRectsCalculator`` + ``RectTransformationCalculator``
from ``pose_detection_to_roi``. The detector gives two keypoints:
  * kp0 = mid-hip center       -> ROI center + start of the rotation vector
  * kp1 = full-body scale point -> ROI size + end of the rotation vector

From them we build a rotated square Region-of-Interest in **image-pixel** space, warp the
frame into the landmark model's 256x256 input, and keep the affine so the model's crop-space
landmarks can be mapped back to the original image.

Constants (MediaPipe pose):
  target_angle = 90 deg, box_size = 2 * dist(kp0, kp1) in pixels, RectTransformation
  scale = 1.25 with square_long (already square here). `scale` is the one to revisit if the
  crop clips the body; it's the documented pose value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

TARGET_ANGLE = math.pi / 2  # 90 degrees
ROI_SCALE = 1.25


@dataclass(frozen=True)
class Rect:
    cx: float          # center x in image pixels
    cy: float          # center y in image pixels
    size: float        # side length in image pixels (square)
    rotation: float    # radians


def _normalize_angle(a: float) -> float:
    """Wrap to (-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def rect_from_keypoints(
    kp0: np.ndarray,
    kp1: np.ndarray,
    image_w: int,
    image_h: int,
    scale: float = ROI_SCALE,
) -> Rect:
    """Build the rotated square ROI from the two normalized ([0,1]) detector keypoints."""
    x0, y0 = kp0[0] * image_w, kp0[1] * image_h
    x1, y1 = kp1[0] * image_w, kp1[1] * image_h
    box_size = 2.0 * math.hypot(x1 - x0, y1 - y0)
    rotation = _normalize_angle(TARGET_ANGLE - math.atan2(-(y1 - y0), x1 - x0))
    return Rect(cx=x0, cy=y0, size=box_size * scale, rotation=rotation)


def crop_affine(rect: Rect, out_size: int) -> np.ndarray:
    """2x3 affine mapping **crop-pixel (x,y) in [0,out_size] -> image-pixel**.

    A crop pixel is placed by: recenter to the crop middle, scale to the ROI side, rotate by
    the ROI angle, translate to the ROI center. This same matrix un-projects landmarks
    (crop coords -> image coords); `cv2.invertAffineTransform` gives image -> crop for warping.
    """
    s = rect.size / out_size
    cos, sin = math.cos(rect.rotation), math.sin(rect.rotation)
    half = out_size / 2.0
    # [X;Y] = R*s*([x;y] - half) + [cx;cy]
    a, b = s * cos, -s * sin
    d, e = s * sin, s * cos
    c = rect.cx - a * half - b * half
    f = rect.cy - d * half - e * half
    return np.array([[a, b, c], [d, e, f]], dtype=np.float32)


def extract_crop(image: np.ndarray, rect: Rect, out_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Warp `image` (H,W,3) into an `out_size` rotated crop. Returns (crop, crop->image affine)."""
    affine = crop_affine(rect, out_size)
    crop = cv2.warpAffine(
        image, affine, (out_size, out_size),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,  # affine maps dst(crop) -> src(image)
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )
    return crop, affine


def project_points(points_xy: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Apply a 2x3 affine to (...,2) points: crop-pixel -> image-pixel."""
    pts = np.asarray(points_xy, dtype=np.float32)
    flat = pts.reshape(-1, 2)
    out = flat @ affine[:, :2].T + affine[:, 2]
    return out.reshape(pts.shape)
