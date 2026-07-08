"""BlazePose pre/post-processing — the pipeline that lives *outside* the neural nets.

MediaPipe implements this as C++ "calculators"; Core ML contains only the nets, so we
reimplement the glue here as a numpy reference (the spec the Swift port in Phase 4 mirrors):

  anchors    - SSD anchor grid for the detector
  detector   - decode raw box/score tensors against anchors + weighted NMS
  roi        - detection keypoints -> rotated square crop (+ its inverse)
  landmarks  - landmark tensor -> image-space 33-landmark pose
  run        - end-to-end: image -> Core ML -> overlay
"""
