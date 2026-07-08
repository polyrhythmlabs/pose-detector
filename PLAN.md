# BlazePose → CoreML: Implementation Plan

Goal: an extremely optimized on-device pose detector for iOS, starting by porting
Google MediaPipe's **BlazePose** to CoreML and running it on the Apple Neural Engine (ANE).

> ## ⚡ Overriding priority: performance & speed
> This project's #1 goal is **inference latency** (and sustained throughput / thermals) on-device,
> ahead of accuracy, code simplicity, or feature breadth. Every design decision below should be made
> through that lens:
> - **ANE-resident** execution is mandatory, not nice-to-have — FP16, ML Program, ops chosen/structured
>   to avoid GPU/CPU fallbacks.
> - **Zero-copy** data path: `CVPixelBuffer` → model → outputs, with normalization baked into the graph;
>   no per-pixel CPU work, no needless `MLMultiArray` copies.
> - **Do less work**: detector-skip tracking, smallest viable variant, smallest viable input resolution,
>   and quantization/palettization whenever they hold accuracy.
> - **Measure everything**: latency (p50/p99), not just averages; per-layer compute-unit placement;
>   energy. A change isn't "done" until it's benchmarked on real hardware.
> - When in doubt, prefer the faster option and document the accuracy cost.

---

## 1. Background: what BlazePose actually is

BlazePose is **not one model**. It's a two-stage pipeline:

1. **Pose Detector** (`pose_detection.tflite`) — an SSD-style detector that finds a person
   and returns a coarse ROI (bounding box + a couple of keypoints used to compute rotation/scale).
   Runs on the full frame.
2. **Pose Landmark** (`pose_landmark_{lite,full,heavy}.tflite`) — takes a 256×256 crop aligned
   to the ROI and regresses **33 landmarks** with `(x, y, z, visibility, presence)` plus a
   segmentation mask. This is the model you run every frame.

Critically, a lot of the MediaPipe pipeline lives **outside** the neural nets, in C++ "calculators":
anchor generation + box decoding + **non-max suppression** for the detector, and ROI cropping /
rotation / coordinate un-projection around the landmark model. **CoreML will only contain the
neural net.** We must reimplement the pre/post-processing ourselves (Swift, or partly as extra
graph ops). Plan for that explicitly — it's where most bugs hide.

Variants and tradeoffs (pick per target device/use-case):
- `lite` — fastest, lowest accuracy
- `full` — balanced (good default)
- `heavy` — most accurate, heaviest

Start with **full**; benchmark `lite` and `heavy` once the pipeline works.

---

## 2. Conversion strategy (decision)

**Chosen path: TFLite → PyTorch reimplementation → CoreML (via coremltools Unified API).**

Why not the alternatives:
- **Direct TFLite → CoreML**: coremltools has *no* TFLite frontend. Dead end.
- **TFLite → ONNX → CoreML**: possible (tf2onnx / `onnx2tf` / PINTO's `tflite2tensorflow`), but
  BlazePose uses custom TFLite ops (e.g. transpose-conv with bias) that translate messily, and
  the `onnx-coreml` frontend is deprecated. Fragile.
- **PyTorch route**: coremltools has first-class PyTorch support (`torch.jit.trace` / `torch.export`),
  and **someone already did the hard part** — [zmurez/MediaPipePyTorch](https://github.com/zmurez/MediaPipePyTorch)
  reimplements BlazePose (and BlazeFace/BlazePalm) in PyTorch *and* ships scripts that load the
  weights straight from the official `.tflite` files (BatchNorm already folded into conv weights by TFLite).

So: get a numerically-correct PyTorch model first, verify it matches TFLite, *then* convert. CoreML
conversion is then the easy, well-trodden step.

Reference assets to pull from:
- `zmurez/MediaPipePyTorch` — PyTorch model defs + weight-loading from tflite.
- `geaxgx/depthai_blazepose` — bundles the actual `.tflite` files (Full/Lite/Heavy) and clean
  Python reference pre/post-processing to copy.
- `qualcomm/MediaPipe-Pose-Estimation` (HuggingFace) — sanity reference / alt weights.
- `vidursatija/BlazeFace-CoreML` — example of this exact PyTorch→CoreML pattern end-to-end.

---

## 3. Project layout

```
PoseML/
  PLAN.md                     # this file
  models/
    tflite/                   # original mediapipe .tflite (source of truth for weights)
    pytorch/                  # ported nn.Module + state_dicts
    coreml/                   # exported .mlpackage outputs
  python/
    convert/                  # weight loading + coremltools conversion scripts
    verify/                   # numerical parity tests (tflite vs torch vs coreml)
    anchors/                  # anchor generation + reference decode/NMS in numpy
  ios/
    PoseML/                   # Swift package / app: capture → preprocess → CoreML → decode → overlay
  Makefile                    # reproduce the whole conversion from scratch
```

---

## 4. Phased implementation

### Phase 0 — Environment & assets (½ day)
- Python env (3.11) with pinned `coremltools` (latest 8.x), `torch`, `tensorflow`/`tflite-runtime`
  (only to run the reference model), `numpy`, `opencv-python`, `netron`.
- Download the official `.tflite` models (detector + the three landmark variants) into `models/tflite/`.
- Open each in **Netron**; record exact input/output tensor names, shapes, dtypes, and the op list.
  Note any custom ops. This document is the contract for everything downstream.
- **Exit criteria:** can run each `.tflite` in Python and get outputs on a test image.

#### Phase 0 result — discovered I/O contract (captured in `models/tflite/io_contract.json`)

**Detector** `pose_detection.tflite` (442 tensors):
- in:  `input_1` `[1, 224, 224, 3]` f32 (NHWC)
- out: `Identity` `[1, 2254, 12]` (per-anchor box+keypoint regressions), `Identity_1` `[1, 2254, 1]` (scores)
- → **2254 anchors**; decode + NMS happen outside the net (Phase 3).

**Landmark** `pose_landmark_{lite,full,heavy}.tflite` (identical signatures; 492 / 535 / 1098 tensors):
- in:  `input_1` `[1, 256, 256, 3]` f32 (NHWC)
- out:
  - `Identity`   `[1, 195]`           → **39 landmarks × 5** (x, y, z, visibility, presence) in crop space
  - `Identity_1` `[1, 1]`             → overall pose-presence score
  - `Identity_2` `[1, 256, 256, 1]`   → segmentation mask
  - `Identity_3` `[1, 64, 64, 39]`    → 39-channel heatmap
  - `Identity_4` `[1, 117]`           → **39 world landmarks × 3** (metric x, y, z)
- Note: 39 = 33 body + 6 auxiliary points. For a latency-first build we likely only need
  `Identity` (+ maybe `Identity_4`); **prune `Identity_2`/`Identity_3` (mask + heatmap) from the
  CoreML graph** unless a feature needs them — they're a large chunk of compute/output bandwidth.
  ⚠️ Caveat discovered in review: MediaPipe's own pipeline **uses the heatmap** — a
  `RefineLandmarksFromHeatmapCalculator` (kernel_size=7) sharpens landmark x/y before projection.
  Pruning it is a deliberate latency-for-accuracy trade (documented in Phase 2/3 below); the
  refinement is implemented in the numpy reference and kicks in when the model is exported with
  `--all-outputs`, so the accuracy cost can be measured in Phase 5.

### Phase 1 — PyTorch parity ✅ DONE
Approach changed after Phase 0: **every op is standard** (CONV_2D, DEPTHWISE_CONV_2D, ADD, PAD,
RESHAPE, RESIZE_BILINEAR, MAX_POOL_2D, CONCATENATION, DEPTH_TO_SPACE, LOGISTIC — no custom ops).
Rather than hand-adapt `zmurez/MediaPipePyTorch` (which targets an older BlazePose version), and
rather than tflite→ONNX→torch (which would pull `tensorflow`/`onnx` and force a protobuf downgrade
that breaks coremltools' `protobuf 7.35`), we built a **small generic tflite→PyTorch graph
converter** (`poseml.tflite_port`):
- `parser.py` — reads graph structure + op options from the flatbuffer (pure-python `tflite`
  schema pkg) and resolved fp16→f32 weights from the LiteRT interpreter. Folds `DENSIFY` (sparse
  detector weights) to dense via a zero-input reference invoke.
- `torch_graph.py` — `TfliteModule`, a traceable `nn.Module` that executes the graph. Tensors kept
  **NHWC-canonical** (matches TFLite axis semantics); conv/pool transpose to NCHW per-op (coremltools
  folds these later). `build(path)` returns the module.

Bugs found & fixed via intermediate-tensor diffing:
- **`DEPTH_TO_SPACE`**: TFLite uses **DCR ordering** (channel innermost) ≠ `F.pixel_shuffle` (CRD).
  Reimplemented with explicit reshape/permute. (Was the detector's only structural break.)
- Resize: TFLite `half_pixel_centers=True` → torch `align_corners=False` (verified to 1e-7 isolated).
- Explicit-`PAD` + `VALID` stride-2 convs (not `SAME`) — so the classic padding-drift trap didn't apply.

**Parity gate** (`poseml.verify.parity`, `make verify`): because fp16 weights make bit-exact
impossible and the seg-mask is numerically ill-conditioned (TFLite's *own* XNNPACK vs reference
kernels disagree by ~0.38 on it), we gate each output at `err(torch vs ref) ≤ max(5e-3, 3×|xnnpack−ref|)`
— "match TFLite at least as well as TFLite matches itself."

**Result — all 4 models PASS** (pytest `python/tests/test_parity.py`):
- landmark `Identity` (33 pose coords): ~1–10e-3 (well-conditioned outputs ≤5e-3)
- detector `Identity`/`Identity_1`: ~6e-4
- seg-mask passes via the noise-floor rule (still slated for pruning in Phase 2)

### Phase 2 — CoreML conversion ✅ DONE
Built `poseml.convert.to_coreml` (`make coreml`) and `poseml.verify.coreml_parity`
(`make coreml-verify`). Both shipping models exported: `models/coreml/pose_detection.mlpackage`
and `models/coreml/pose_landmark_full.mlpackage` (~6 MB each, fp16).

- **Trace**: the NHWC `TfliteModule` is wrapped in an `ImageFrontEnd` that takes channel-first
  `[1,3,H,W]` (Core ML's image layout) and transposes to NHWC internally — the transpose is
  folded away by coremltools' layout passes. `torch.jit.trace` with a fixed-res dummy input.
- **Convert** (coremltools Unified API): `convert_to="mlprogram"`,
  `compute_precision=FLOAT16` (ANE), `compute_units=ALL`, `minimum_deployment_target=iOS17`.
  - **Image input** via `ct.ImageType(color_layout=RGB)` with **per-role** scale/bias baked in —
    the model takes a `CVPixelBuffer` directly and Swift does no per-pixel math. The ranges match
    each MediaPipe graph's `ImageToTensorCalculator output_tensor_float_range`: **detector
    `[-1,1]`** (`scale=2/255, bias=-1`; pose_detection_cpu.pbtxt) and **landmark `[0,1]`**
    (`scale=1/255`; pose_landmark_by_roi_cpu.pbtxt). (An earlier build fed the detector `[0,1]`
    — wrong input distribution; caught in the pre-Phase-4 review, fixed and re-exported.)
  - **Outputs renamed** for Swift: detector → `box_coords` / `box_scores`;
    landmark → `landmarks` / `pose_flag` / `world_landmarks`.
  - **Mask + heatmap pruned** by default: the front end returns only the shipping heads, so
    coremltools dead-code-eliminates `Identity_2`/`Identity_3` from the graph. `--all-outputs`
    keeps them (adds `segmentation` / `heatmap`). **Documented accuracy trade-off:** MediaPipe
    refines landmark x/y from the heatmap (`RefineLandmarksFromHeatmap`, kernel 7); the default
    export skips that (latency first). The refinement is ported in `poseml.pipeline.landmarks`
    and applied automatically when a `heatmap` output is present — measure the delta in Phase 5.
- **Parity** feeds *bit-identical* input to both sides — a random uint8 image to Core ML
  (which divides by 255 internally) and the same `uint8/255` float to tflite — so input
  quantization is not a confound. Two tiers:
  - **Conversion fidelity** (`--precision fp32`): Core ML matches tflite to ~1e-3 → the
    graph translation is exact.
  - **FP16 budget** (shipping): fp16 *activation* rounding diverges more on adversarial
    **random-noise** input (landmark coords ≤~2.7 px on the 0..256 scale; detector well within
    tolerance). Real in-distribution frames will be far tighter; end-to-end accuracy is
    re-validated in Phase 3.
- **Exit criteria:** ✅ `.mlpackage` for detector + landmark(full); fp32 parity exact, fp16
  within the documented budget. (ANE *placement* is confirmed on-device in Phase 5 with Instruments.)

### Phase 3 — Post/pre-processing & glue ✅ DONE (numpy reference)
Built the whole pre/post chain as a numpy reference under `poseml.pipeline` — the spec the
Swift port (Phase 4) mirrors. Unit-tested piecewise (`python/tests/test_pipeline.py`, 11 tests,
no model files needed) and validated end-to-end on a real photo (`make pose IMG=...`): the
33-landmark skeleton lands cleanly on a person in a warrior yoga pose.
- **`anchors.py`** — faithful port of MediaPipe `SsdAnchorsCalculator` (num_layers=5,
  strides=[8,16,32,32,32], interpolated-scale anchor); yields exactly **2254** anchor centers.
  Test asserts count + layout (cell centers, per-cell duplication, layer boundaries).
- **`detector.py`** — vectorized `TensorsToDetections` decode (reverse_output_order x,y,w,h;
  x/y/w/h_scale=224; overflow-safe sigmoid) + **weighted NMS** (score-weighted cluster mean,
  MediaPipe's default). Tests: zero-regression recovers the anchor, scale/offset, NMS
  averages a cluster / keeps disjoint boxes, threshold gating.
- **`roi.py`** — `AlignmentPointsRects` + `RectTransformation`: kp0=mid-hip center,
  kp1=full-body scale point → rotated square ROI (box_size=2·dist, ×1.25, target_angle 90°).
  `crop_affine` builds the crop→image 2×3 (used both to `cv2.warpAffine` the 256 crop and to
  un-project landmarks). Tests: upright-person rotation≈0, ROI center, affine round-trip.
- **`landmarks.py`** — `landmarks[1,195]` → 33 image-space landmarks via the inverse affine;
  z projected per MediaPipe (`z * rect.width`, image-width-normalized — comparable across
  frames as the tracking ROI resizes); visibility/presence sigmoids; exposes aux landmarks
  33/34 (the tracking ROI seeds) and `world_landmarks`/`pose_flag` helpers. Also ports
  `RefineLandmarksFromHeatmap` (used when the model ships the heatmap head; see Phase 2).
- **`run.py`** — end-to-end on one image: letterbox → Core ML detector → decode+NMS → ROI →
  Core ML landmark → un-project → skeleton overlay. `make pose IMG=path.jpg`.
- **Exit criteria:** ✅ correct 33-landmark overlay on a test image.
- **Deferred to Phase 4/5:** the **detector-skip tracking loop** (derive next-frame ROI from the
  previous frame's aux landmarks + `pose_flag`; the seeds are already exposed) — belongs with the
  live video path; and porting this reference to Swift. Note: MediaPipe's exact ROI `scale`
  (1.25) is the documented pose value and matched visually here; re-confirm if crops clip.

### Phase 4 — iOS integration ✅ code-complete (on-device visual check pending)
Built as planned around **direct `MLModel`** (not Vision — the two-model tracking loop doesn't
fit Vision's one-request shape, and direct control keeps compute-unit/buffer choices ours).

- **`ios/PoseMLKit`** (Swift package, the pipeline): straight port of the Phase-3 numpy
  reference — `Anchors` / `DetectorDecode` (decode + weighted NMS) / `ROI` (alignment-points
  rect + crop affine) / `LandmarkDecode` / `Letterbox`, all in `Double` to match the reference.
  `PixelBufferWarp` does the frame→224 letterbox and frame→256 rotated ROI crop on the GPU
  (CoreImage, color management disabled so raw pixels flow through; models bake in their own
  normalization — zero per-pixel CPU work). `PosePipeline` runs the two-stage loop **with
  detector-skip tracking**: aux landmarks 33/34 + `pose_flag ≥ 0.5` seed the next frame's ROI,
  so steady-state frames run only the landmark model; the detector re-runs on track loss.
- **Parity harness (the #1 risk mitigation):** `make fixtures` dumps seeded input→expected JSON
  from the numpy reference for every stage; `make ios-test` (`swift test`, runs on macOS) replays
  them against the Swift port (anchors exact-2254, decode+NMS, ROI/affine, landmark projection,
  letterbox geometry, sigmoid), plus pixel-level warp tests (orientation gradients catch flips)
  and a real-model smoke test (compiles the .mlpackages, runs the full frame path).
  `POSEML_TEST_IMAGE=person.jpg` adds a real end-to-end check incl. the tracking fast path.
- **`ios/PoseMLApp`** (minimal SwiftUI app): `AVCaptureSession` (720p BGRA, portrait-rotated
  buffers, `alwaysDiscardsLateVideoFrames` + synchronous inference on the camera queue = always
  processes the freshest frame), skeleton overlay via SwiftUI `Canvas` (aspect-fill mapping
  matching the preview layer), HUD with latency/fps/pose-flag + detector-ran indicator.
  Project generated by **xcodegen** from `ios/project.yml` (`make ios-gen` / `make ios-build`);
  the `.mlpackage`s build into the app as compiled `.mlmodelc` resources.
- **Exit criteria:** live pose overlay on-device — code-complete and simulator/device builds are
  green; needs a run on real hardware (open `ios/PoseML.xcodeproj`, set a signing team, run).
- **Deferred to Phase 5:** landmark smoothing (MediaPipe's OneEuro/velocity filters) if the
  overlay jitters; latency instrumentation beyond the HUD (Instruments, per-layer placement).

### Phase 5 — Optimization & benchmarking (ongoing)
- **Measure first**: use Xcode's Core ML Instruments template + `coremltools` performance report
  to see per-layer compute-unit placement. Confirm the landmark model lands on **ANE**, not GPU/CPU.
- Fix ANE fallbacks: some ops force GPU/CPU; reshape/restructure or use coremltools passes to keep
  the graph ANE-resident.
- **Quantization / palettization**: try `coremltools.optimize` (FP16 → INT8 / 6-bit palettization,
  weight pruning) and measure the accuracy↔latency↔size tradeoff per variant.
- Pipeline the two models, use the tracking shortcut (Phase 3), and minimize CPU↔ANE copies
  (keep everything in `CVPixelBuffer`/`MLMultiArray` form).
- Target: full model comfortably real-time (well under 16 ms/frame for 60fps) on recent A-series.
- **Exit criteria:** documented latency/accuracy table for lite/full/heavy on target devices.

---

## 5. Top risks & mitigations
- **Pre/post-processing mismatch** (anchors, NMS, ROI affine, coord un-projection) — the #1 source
  of "model runs but output is garbage." Mitigation: keep a numpy reference and diff Swift against it
  at every stage, not just end-to-end.
- **Conv padding drift** (TFLite SAME vs PyTorch) — caught in Phase 1 parity tests.
- **ANE op fallbacks** silently moving work to GPU/CPU — caught with Instruments in Phase 5.
- **FP16 accuracy loss** — usually fine for pose, but verify visibility thresholds still behave.
- **Licensing**: MediaPipe models are Apache-2.0; fine to use. Note attribution.

## 6. Suggested first concrete step
Phase 0 + the start of Phase 1: stand up the Python env, pull the `.tflite` files and the
`zmurez/MediaPipePyTorch` port, and get a single test image producing matching outputs from both
TFLite and PyTorch. Everything else builds on that parity foundation.
