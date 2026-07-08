# PoseML

An extremely optimized on-device pose detector for iOS. First milestone: port MediaPipe
**BlazePose** to **CoreML** and run it on the Apple Neural Engine. **Performance/latency is the
overriding priority** — see [`PLAN.md`](./PLAN.md).

## Toolchain (Python, conversion side)

Fully self-contained via [`uv`](https://docs.astral.sh/uv/) — pinned to Python 3.11, project-local
`.venv`, locked deps in `uv.lock`.

```bash
make setup     # uv sync — create/sync the venv (all dependency groups)
make models    # download official BlazePose .tflite models -> models/tflite/
make inspect   # dump each model's I/O contract -> models/tflite/io_contract.json
make verify    # parity test: PyTorch port vs every .tflite reference
make coreml        # convert detector + landmark(full) -> models/coreml/*.mlpackage (fp16, ANE)
make coreml-verify # Core ML vs tflite parity (fp16 budget + strict fp32 fidelity)
make pose IMG=person.jpg  # end-to-end: image -> detector -> ROI -> landmark -> overlay PNG
make lint      # ruff
```

## iOS (Phase 4)

- **`ios/PoseMLKit`** — Swift package: the on-device pipeline (anchors, detector decode +
  weighted NMS, ROI affine, landmark un-projection, GPU letterbox/crop) and `PosePipeline`,
  the two-stage `MLModel` driver with detector-skip tracking.
- **`ios/PoseMLApp`** — minimal SwiftUI camera app with a live skeleton overlay + latency HUD.

```bash
make fixtures  # regenerate numpy-reference JSON fixtures for the Swift parity tests
make ios-test  # swift test — Swift port vs numpy fixtures (+ real-model smoke test on macOS)
make ios-gen   # regenerate ios/PoseML.xcodeproj from ios/project.yml (brew install xcodegen)
make ios-build # compile-check the app for the iOS simulator (run `make coreml` first)
```

To run on a device: `make coreml && make ios-gen`, open `ios/PoseML.xcodeproj`, set your
signing team on the PoseMLApp target, build & run. The Swift pipeline is fixture-tested
against the numpy reference stage-by-stage — if you change `poseml.pipeline`, rerun
`make fixtures && make ios-test`.

The tflite→PyTorch port lives in `poseml.tflite_port` — `build("models/tflite/pose_landmark_full.tflite")`
returns a traceable `nn.Module` numerically equivalent to the .tflite (no separate checkpoint).

Dependency groups (in `pyproject.toml`):
- **core** — `coremltools`, `torch`, `numpy`, `opencv`, `pillow` (port + convert)
- **reference** — `ai-edge-litert` (run original `.tflite` for parity checks only)
- **inspect** — `netron`
- **dev** — `ruff`, `pytest`

## Layout

```
models/{tflite,pytorch,coreml}/   model binaries (not committed; reproduced via make)
python/poseml/{convert,verify,pipeline}/  conversion toolchain (importable as `poseml`)
ios/                              Swift app + on-device pipeline
PLAN.md                           full implementation plan
```

## Status
- **Phase 0 (env + assets + I/O contract): done.** See `models/tflite/io_contract.json`.
- **Phase 1 (PyTorch parity): done.** Generic tflite→PyTorch port; all 4 models pass `make verify`.
- **Phase 2 (CoreML conversion): done.** `make coreml` → fp16 ML Programs with a `CVPixelBuffer`
  image input (per-role normalization baked in: detector `[-1,1]`, landmark `[0,1]`),
  Swift-friendly output names, mask+heatmap pruned (a documented accuracy trade — see PLAN.md).
  `make coreml-verify` passes (fp32 conversion exact to ~1e-3; fp16 within the documented budget).
- **Phase 3 (pre/post-processing): done (numpy reference).** `poseml.pipeline` — SSD anchors,
  detector decode + weighted NMS, ROI affine crop, landmark un-projection. Unit-tested + validated
  end-to-end (`make pose IMG=...` draws a correct 33-landmark overlay). The spec for the Swift port.
- **Phase 4 (iOS integration): code-complete.** `ios/PoseMLKit` (Swift pipeline port,
  fixture-tested against the numpy reference; two-stage `MLModel` driver with detector-skip
  tracking) + `ios/PoseMLApp` (SwiftUI camera app, live skeleton overlay). Simulator/device
  builds green; awaiting an on-device visual check.
- Next: Phase 5 — on-device benchmarking & optimization (ANE placement, quantization, variants).
