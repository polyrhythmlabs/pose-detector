"""End-to-end BlazePose pipeline on a single image, using the exported Core ML models.

Chains the whole thing: letterbox -> Core ML detector -> decode + NMS -> ROI crop ->
Core ML landmark -> un-project -> draw the 33-landmark skeleton. This is the numpy/Python
reference the Swift port (Phase 4) mirrors, and the way to eyeball correctness of the pre/post
math on a real photo.

Usage:
    uv run python -m poseml.pipeline.run --image person.jpg --out overlay.png
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from poseml.models_manifest import COREML_DIR
from poseml.pipeline.anchors import POSE_DETECTION
from poseml.pipeline.detector import DecodeOptions, Detection, detect
from poseml.pipeline.landmarks import (
    PoseLandmarks,
    decode_landmarks,
    pose_presence,
    refine_from_heatmap,
)
from poseml.pipeline.roi import Rect, extract_crop, rect_from_keypoints

# Detector input size comes from the anchor config so letterbox, anchor grid, and box
# decode (DecodeOptions.scale) can never disagree.
DETECTOR_SIZE = POSE_DETECTION.input_w
LANDMARK_SIZE = 256

# MediaPipe BlazePose 33-landmark skeleton.
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]


@dataclass
class Letterbox:
    size: int      # side of the padded square this maps back from
    src_w: int     # source dims are captured here so the un-mapping can't be fed a
    src_h: int     # mismatched pair
    scale: float
    pad_x: float
    pad_y: float

    def to_source_norm(self, xy: np.ndarray) -> np.ndarray:
        """Map points normalized to the padded square back to source-normalized [0,1]."""
        px = (xy[..., 0] * self.size - self.pad_x) / self.scale / self.src_w
        py = (xy[..., 1] * self.size - self.pad_y) / self.scale / self.src_h
        return np.stack([px, py], axis=-1)


def letterbox(image_rgb: np.ndarray, size: int) -> tuple[np.ndarray, Letterbox]:
    """Resize preserving aspect ratio into a centered `size`x`size` square (black pad)."""
    h, w = image_rgb.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((size, size, 3), dtype=np.uint8)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    out[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return out, Letterbox(size=size, src_w=w, src_h=h, scale=scale, pad_x=pad_x, pad_y=pad_y)


class PoseModels:
    """Loads the two Core ML models once and runs the two-stage pipeline.

    `refine_heatmap` applies MediaPipe's RefineLandmarksFromHeatmap step; it requires a
    landmark model exported with `--all-outputs` (the shipping export prunes the heatmap
    head, and the Swift port matches that shipping behavior — keep this off when using
    the reference to validate the Swift pipeline).
    """

    def __init__(self, detector_path: Path, landmark_path: Path, refine_heatmap: bool = False):
        import coremltools as ct

        self.detector = ct.models.MLModel(str(detector_path))
        self.landmark = ct.models.MLModel(str(landmark_path))
        self.refine_heatmap = refine_heatmap
        if refine_heatmap:
            outs = [o.name for o in self.landmark.get_spec().description.output]
            if "heatmap" not in outs:
                raise ValueError(
                    "refine_heatmap needs a landmark model exported with --all-outputs "
                    f"(outputs: {outs})"
                )

    @staticmethod
    def _predict(model, image_rgb: np.ndarray) -> dict:
        return model.predict({"image": Image.fromarray(image_rgb, "RGB")})

    def detect_person(self, image_rgb: np.ndarray, opt: DecodeOptions) -> Detection | None:
        padded, lb = letterbox(image_rgb, DETECTOR_SIZE)
        out = self._predict(self.detector, padded)
        dets = detect(out["box_coords"], out["box_scores"], opt=opt)
        if not dets:
            return None
        h, w = image_rgb.shape[:2]
        # re-express the winner entirely in source-normalized coords (not detector-frame),
        # so the returned Detection is internally consistent for downstream consumers
        best = dets[0]
        return replace(
            best,
            box=lb.to_source_norm(best.box.reshape(2, 2)).reshape(4),
            keypoints=lb.to_source_norm(best.keypoints),
        )

    def landmarks_in_roi(self, image_rgb: np.ndarray, rect: Rect) -> tuple[PoseLandmarks, float]:
        crop, affine = extract_crop(image_rgb, rect, LANDMARK_SIZE)
        out = self._predict(self.landmark, crop)
        raw = out["landmarks"]
        if self.refine_heatmap:
            raw = refine_from_heatmap(raw, out["heatmap"])
        lm = decode_landmarks(raw, affine, image_w=image_rgb.shape[1])
        return lm, pose_presence(out["pose_flag"])

    def run(self, image_rgb: np.ndarray, opt: DecodeOptions) -> tuple[PoseLandmarks, Rect] | None:
        det = self.detect_person(image_rgb, opt)
        if det is None:
            return None
        h, w = image_rgb.shape[:2]
        rect = rect_from_keypoints(det.keypoints[0], det.keypoints[1], w, h)
        lm, _ = self.landmarks_in_roi(image_rgb, rect)
        return lm, rect


def draw_overlay(image_bgr: np.ndarray, lm: PoseLandmarks, vis_thresh: float = 0.5) -> np.ndarray:
    out = image_bgr.copy()
    pts = lm.image_xy.astype(int)
    for a, b in POSE_CONNECTIONS:
        if lm.visibility[a] >= vis_thresh and lm.visibility[b] >= vis_thresh:
            cv2.line(out, tuple(pts[a]), tuple(pts[b]), (0, 255, 0), 2)
    for i, (x, y) in enumerate(pts):
        if lm.visibility[i] >= vis_thresh:
            cv2.circle(out, (x, y), 3, (0, 0, 255), -1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", help="overlay output path (default: <image>.pose.png)")
    ap.add_argument("--detector", default=str(COREML_DIR / "pose_detection.mlpackage"))
    ap.add_argument("--landmark", default=str(COREML_DIR / "pose_landmark_full.mlpackage"))
    ap.add_argument("--min-score", type=float, default=0.5, help="detector score threshold")
    ap.add_argument("--refine-heatmap", action="store_true",
                    help="apply MediaPipe's heatmap refinement (model must be exported "
                         "with --all-outputs)")
    args = ap.parse_args()

    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        raise SystemExit(f"could not read image: {args.image}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    models = PoseModels(
        Path(args.detector), Path(args.landmark), refine_heatmap=args.refine_heatmap)
    result = models.run(image_rgb, DecodeOptions(min_score=args.min_score))
    if result is None:
        print("no pose detected")
        return 1

    lm, rect = result
    n_vis = int((lm.visibility >= 0.5).sum())
    print(f"pose found: {n_vis}/33 landmarks visible; ROI center=({rect.cx:.0f},{rect.cy:.0f}) "
          f"size={rect.size:.0f}px rot={np.degrees(rect.rotation):.1f}deg")

    out_path = args.out or f"{Path(args.image).with_suffix('')}.pose.png"
    cv2.imwrite(out_path, draw_overlay(image_bgr, lm))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
