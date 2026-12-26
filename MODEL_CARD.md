# Model Card — `fursuit-af` (`v0.1.0-experimental`)

## Overview
Two-class detector for **fursuit photography autofocus**:
- `0`: `fursuit_head`
- `1`: `fursuit_eye`

Designed for both **off-camera real-time AF** (cross-brand via ONNX) and **on-camera Panasonic LUMIX DC-S5M2 / DC-S5M2X VIPNano-DI NPU** (`hw_target=0x84`, `VPMN v0x00010014`).

## Dataset Summary (not redistributed)
- Total: `904` images (`train=769` with `193` hard negatives; `val=135` with `34` hard negatives, ~25% negative ratio).
- Hard negatives include portraits, pets, plushies, statues, and cluttered backgrounds.
- Training/calibration images are **not distributed** to respect performer/photographer privacy and copyright.

## Models & Benchmarks

### 1. `general-yolo11n-640` (`AGPL-3.0`)
- Base: Ultralytics `YOLO11n`, `640×640` RGB input, 100 epochs (`fursuit_v3`).
- Final epoch validation metrics (`results.csv`): `P=0.9152`, `R=0.8219`, `mAP50=0.8729`, `mAP50-95=0.5746`.
- Note: `fursuit_best.pt` and `fursuit_best.onnx` had local filesystem metadata strings scrubbed (weights unchanged).

### 2. `edge-yolox-320-kd` (`MIT`)
- Lightweight MobileNetV2-based `320×256` RGB YOLOX-style distilled model (`3.29 MB` ONNX).

### 3. `lumix-s5m2-vipnano-v4` (`MIT`)
- Architecture: pool-safe slim stem + pretrained `MobileNetV2` (`features[5:13]`, BSD-3-Clause) + 64ch PAN-FPN + decoupled DWConv heads (`602,405` post-fold params).
- Input contract: dual-plane `IMAGE_NV12` `320×256` (`Y: [320,256,1,1]`, `UV: [320,128,1,1]`, `UINT8`, `quan=NONE`), **strictly top-left `(0, 0)` aligned** (`3:2 → 320×212` + 44px bottom black bar; trained mixed `3:2` 75% / `16:9` 15% / `4:3` 10%).
- Output contract: `[7, 1680, 1]` `UINT8 AFFINE_ASYMM` (`scale=0.019829943776, zp=123`), anchors `40×32 → 20×16 → 10×8`, channels `[dx, dy, log(w/s), log(h/s), sigmoid(obj), sigmoid(head), sigmoid(eye)]`.
- Compiler settings: Acuity `6.0.12` (`--algorithm normal`, 150 top-left NV12 calib images) + `TIM-VX v1.1.50` (`6.4.11`) emitting `VPMN v0x00010014`.
- Key optimizations:
  - Per-scale `Sigmoid` before `Concat` (prevents raw logit range leak; reduced output scale from `0.05734` to `0.01983`).
  - `obj_alpha = 1.50` folded directly into `obj_preds` Conv2d (zero extra ops).
  - Post-fold `mv2_c3` / `stage4` DWConv dead-channel weight clamp `[-8.0, +8.0]` (`48` scalar weights, `post-cap corr=0.999468`).
- Validation (`val=135`, exact `1RHorizon` decoder: no sigmoid, no `+0.5`, `raw[4]==zp` skip, `NMS=0.30`, `Top-10/cls`):
  - `@0.15`: `H 55.2/69.7`, `E 62.1/70.9`, `Neg 21/34 (28 FP)`
  - `@0.30`: `H 81.7/67.8`, `E 73.4/70.9`, `Neg 28/34 (10 FP)`
  - `@0.70`: **`H 93.9/61.2`, `E 84.8/70.4`, `Neg 34/34 (0 FP)`** (identical to FP32)
- Live `TIM-VX v1.1.50` top-left NV12 simulator parity (vs `onnxruntime`):
  - `obj corr = 0.997–0.999`, `head IoU = 0.937–0.940`, `eye IoU = 0.893–0.901` on positive samples.
  - Zero false positives on hard negative statue test frame (`obj raw_u8 = [123, 124]`).

## Known Limitations
- **`lumix-s5m2-vipnano-v4` has NOT yet been physically flashed onto a DC-S5M2 / DC-S5M2X camera.** Treat as experimental.
- Small training set (`769` images): extreme backlighting, unusual fursuit eye meshes, heavy occlusion, or very low light may cause missed detections or false positives.
- `cls0/cls1` (`head/eye`) semantics mapped onto non-human stock slots (`6th Train` / `7th Airplane`) may require on-camera UI box verification.

## Safety & Ethics
- Intended strictly for non-invasive photography autofocus assistance.
- Never flash camera firmware without dual EEPROM backups, full battery (≥80%), and verified rollback files.
