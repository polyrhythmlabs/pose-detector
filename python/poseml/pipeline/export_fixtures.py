"""Dump JSON fixtures from the numpy reference pipeline for the Swift parity tests.

The Swift port (`ios/PoseMLKit`) must reproduce this package's pre/post-processing math
exactly — PLAN.md's #1 risk is a silent Swift/numpy divergence. This script feeds seeded
synthetic inputs through the numpy reference and records input → expected-output pairs
for every stage (anchors, detector decode + weighted NMS, ROI rect/affine, landmark
decode/projection, letterbox geometry). `swift test` replays them against the Swift
implementations. No model files needed; the fixtures are deterministic (fixed seed) and
committed so the Swift tests run standalone.

Usage:
    uv run python -m poseml.pipeline.export_fixtures
"""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np

from poseml.models_manifest import REPO_ROOT
from poseml.pipeline._math import sigmoid
from poseml.pipeline.anchors import POSE_DETECTION, generate_anchors
from poseml.pipeline.detector import DecodeOptions, detect
from poseml.pipeline.landmarks import decode_landmarks, pose_presence, world_landmarks
from poseml.pipeline.roi import Rect, crop_affine, project_points, rect_from_keypoints
from poseml.pipeline.run import letterbox

FIXTURES_DIR = REPO_ROOT / "ios" / "PoseMLKit" / "Tests" / "PoseMLKitTests" / "Fixtures"
SEED = 20260707


def _tolist(a) -> list:
    return np.asarray(a, dtype=np.float64).tolist()


def anchors_fixture() -> dict:
    centers = generate_anchors(POSE_DETECTION)
    return {"count": len(centers), "centers": _tolist(centers)}


def detector_fixture(rng: np.random.Generator) -> dict:
    """Synthetic detector tensors with a few boosted anchor clusters + expected detections."""
    anchors = generate_anchors(POSE_DETECTION)
    n = len(anchors)
    raw_boxes = np.zeros((n, 12), dtype=np.float32)
    raw_boxes[:, 0:2] = rng.uniform(-15, 15, (n, 2))    # dx, dy
    raw_boxes[:, 2:4] = rng.uniform(40, 120, (n, 2))    # w, h
    raw_boxes[:, 4:12] = rng.uniform(-20, 20, (n, 8))   # 4 keypoints
    raw_scores = rng.normal(-8.0, 1.0, n).astype(np.float32)

    # Three spatial clusters of confident anchors -> NMS has real merging to do.
    for cx, cy, logit in [(0.3, 0.4, 3.5), (0.7, 0.6, 2.5), (0.5, 0.9, 1.5)]:
        near = np.hypot(anchors[:, 0] - cx, anchors[:, 1] - cy) < 0.05
        raw_scores[near] = logit + rng.normal(0, 0.25, int(near.sum()))

    opt = DecodeOptions()
    dets = detect(raw_boxes[None], raw_scores[None, :, None], opt=opt)
    return {
        "raw_boxes": _tolist(raw_boxes),
        "raw_scores": _tolist(raw_scores),
        "options": {
            "num_keypoints": opt.num_keypoints, "scale": opt.scale,
            "score_clip": opt.score_clip, "min_score": opt.min_score,
            "min_suppression_iou": opt.min_suppression_iou,
        },
        "expected": [
            {"box": _tolist(d.box), "score": d.score, "keypoints": _tolist(d.keypoints)}
            for d in dets
        ],
    }


def roi_fixture() -> dict:
    """kp pairs -> Rect + crop->image affine + projected sample points."""
    cases = []
    kp_cases = [
        # (kp0, kp1, w, h) — upright person (kp1 above kp0), rotated, near-edge.
        ((0.5, 0.6), (0.5, 0.3), 640, 480),
        ((0.4, 0.55), (0.62, 0.21), 1280, 720),
        ((0.1, 0.9), (0.15, 0.5), 480, 640),
        ((0.52, 0.48), (0.31, 0.77), 1920, 1080),
    ]
    sample_pts = np.array(
        [[0.0, 0.0], [128.0, 128.0], [256.0, 256.0], [37.5, 201.25]], dtype=np.float32
    )
    for kp0, kp1, w, h in kp_cases:
        rect = rect_from_keypoints(np.array(kp0), np.array(kp1), w, h)
        affine = crop_affine(rect, 256)
        cases.append({
            "kp0": list(kp0), "kp1": list(kp1), "image_w": w, "image_h": h,
            "rect": asdict(rect),
            "affine": _tolist(affine),
            "sample_crop_points": _tolist(sample_pts),
            "projected_points": _tolist(project_points(sample_pts, affine)),
        })
    return {"crop_size": 256, "cases": cases}


def landmarks_fixture(rng: np.random.Generator) -> dict:
    """Raw landmark tensors + a rotated-ROI affine -> expected image-space pose."""
    raw = np.zeros((39, 5), dtype=np.float32)
    raw[:, 0:2] = rng.uniform(0, 256, (39, 2))     # x, y crop pixels
    raw[:, 2] = rng.uniform(-200, 200, 39)         # z (crop units)
    raw[:, 3:5] = rng.uniform(-6, 6, (39, 2))      # visibility / presence logits
    raw = raw.reshape(1, 195)

    image_w, image_h = 1280, 720
    rect = Rect(cx=700.0, cy=380.0, size=520.0, rotation=0.35)
    affine = crop_affine(rect, 256)
    lm = decode_landmarks(raw, affine, image_w=image_w)

    raw_world = rng.uniform(-1, 1, (1, 117)).astype(np.float32)
    raw_flag = np.array([[1.7]], dtype=np.float32)
    return {
        "raw": _tolist(raw),
        "rect": asdict(rect),
        "affine": _tolist(affine),
        "image_w": image_w,
        "image_h": image_h,
        "expected": {
            "image_xy": _tolist(lm.image_xy),
            "z": _tolist(lm.z),
            "visibility": _tolist(lm.visibility),
            "presence": _tolist(lm.presence),
            "aux_xy": _tolist(lm.aux_xy),
        },
        "raw_world": _tolist(raw_world),
        "expected_world": _tolist(world_landmarks(raw_world)),
        "raw_pose_flag": 1.7,
        "expected_pose_flag": pose_presence(raw_flag),
    }


def letterbox_fixture() -> dict:
    """Letterbox geometry (scale/pads) + padded-square -> source-normalized mapping."""
    cases = []
    sample = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [0.13, 0.87]], dtype=np.float32)
    for (w, h), size in [((640, 480), 224), ((480, 640), 224), ((1920, 1080), 224),
                         ((1280, 720), 256), ((720, 1280), 256)]:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        _, lb = letterbox(img, size)
        cases.append({
            "src_w": w, "src_h": h, "size": size,
            "scale": lb.scale, "pad_x": lb.pad_x, "pad_y": lb.pad_y,
            "sample_points": _tolist(sample),
            "source_norm": _tolist(lb.to_source_norm(sample)),
        })
    return {"cases": cases}


def sigmoid_fixture() -> dict:
    """Overflow-safe sigmoid spot checks (the detector clips logits to +-100)."""
    xs = np.array([-100.0, -20.0, -1.5, 0.0, 0.3, 8.0, 100.0])
    return {"x": _tolist(xs), "y": _tolist(sigmoid(xs))}


def main() -> int:
    rng = np.random.default_rng(SEED)
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    fixtures = {
        "anchors.json": anchors_fixture(),
        "detector_decode.json": detector_fixture(rng),
        "roi.json": roi_fixture(),
        "landmarks_decode.json": landmarks_fixture(rng),
        "letterbox.json": letterbox_fixture(),
        "sigmoid.json": sigmoid_fixture(),
    }
    for name, data in fixtures.items():
        path = FIXTURES_DIR / name
        path.write_text(json.dumps(data))
        print(f"wrote {path.relative_to(REPO_ROOT)} ({path.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
