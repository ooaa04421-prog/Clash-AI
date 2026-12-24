# Clash AI (work-v8)

Branch based on `architecture-stage-a` with **v8 `best_185` YOLO** as the primary local arena detector.

## Changes
- Primary inference: `OnnxArenaDetector` + `best_185.onnx` (ONNX Runtime Android)
- Labels: 185 classes matching the v8 weights
- KataCR dual net remains optional fallback only
- Legacy models retained in assets when present

## Build
CI workflow builds APK after applying this tree onto `Clash-AI-v0.1-source.zip`.
