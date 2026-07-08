"""SSD anchor grid for the BlazePose detector.

Faithful port of MediaPipe's ``SsdAnchorsCalculator::GenerateAnchors`` with the
``pose_detection`` options. The anchors are a pure function of the model config, so we
generate them once and treat the (N, 2) array of centers as a constant shipped with the
model. For pose_detection this yields exactly **2254** anchors.

Config (MediaPipe pose_detection ``SsdAnchorsCalculatorOptions``):
  num_layers=5, input=224x224, min_scale=0.1484375, max_scale=0.75,
  strides=[8,16,32,32,32], anchor_offset=(0.5, 0.5), aspect_ratios=[1.0],
  interpolated_scale_aspect_ratio=1.0, fixed_anchor_size=True.

With ``fixed_anchor_size`` every anchor is a unit box (w=h=1), so only the (x, y) center
matters downstream — that is all we return. Anchor order is layer -> row (y) -> col (x) ->
per-cell anchor, matching the detector's output row-major over each feature map.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class AnchorOptions:
    # min_scale/max_scale from the MediaPipe config are omitted: with fixed_anchor_size
    # they only affect anchor w/h, which is never used (unit boxes; centers are all that
    # matter downstream).
    num_layers: int = 5
    input_h: int = 224
    input_w: int = 224
    anchor_offset_x: float = 0.5
    anchor_offset_y: float = 0.5
    strides: tuple[int, ...] = (8, 16, 32, 32, 32)
    aspect_ratios: tuple[float, ...] = (1.0,)
    interpolated_scale_aspect_ratio: float = 1.0
    reduce_boxes_in_lowest_layer: bool = False


POSE_DETECTION = AnchorOptions()


@lru_cache(maxsize=None)
def generate_anchors(opt: AnchorOptions = POSE_DETECTION) -> np.ndarray:
    """Return anchor centers as an ``(N, 2)`` float32 array of ``(x, y)`` in [0, 1].

    Cached: the anchors are a pure function of the (frozen, hashable) options, so repeated
    calls in a per-frame loop reuse one array. Callers must treat the result as read-only.
    """
    n = len(opt.strides)
    centers: list[tuple[float, float]] = []
    layer = 0
    while layer < opt.num_layers:
        stride = opt.strides[layer]
        fm_h = int(np.ceil(opt.input_h / stride))
        fm_w = int(np.ceil(opt.input_w / stride))
        # One inner walk over the merged same-stride layers, mirroring MediaPipe: it both
        # counts the per-cell anchors and advances `layer` past the group.
        per_cell = 0
        while layer < n and opt.strides[layer] == stride:
            if layer == 0 and opt.reduce_boxes_in_lowest_layer:
                per_cell += 3  # {1.0, 2.0, 0.5}
            else:
                per_cell += len(opt.aspect_ratios)
                if opt.interpolated_scale_aspect_ratio > 0.0:
                    per_cell += 1  # the extra interpolated-scale anchor
            layer += 1
        for y in range(fm_h):
            y_center = (y + opt.anchor_offset_y) / fm_h
            for x in range(fm_w):
                x_center = (x + opt.anchor_offset_x) / fm_w
                centers.extend([(x_center, y_center)] * per_cell)

    return np.asarray(centers, dtype=np.float32)
