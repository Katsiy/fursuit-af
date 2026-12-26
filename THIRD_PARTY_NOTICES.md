# Third-Party Notices

1. **Ultralytics YOLO11 (`models/general-yolo11n-640/`)**
   - License: **AGPL-3.0** (`https://github.com/ultralytics/ultralytics`)
   - Note: `fursuit_best.pt` and `fursuit_best.onnx` were trained using Ultralytics YOLO11n. Distribution and derivative works of those files must comply with AGPL-3.0 (or a commercial Ultralytics license).

2. **torchvision MobileNetV2 Pretrained Backbone (`models/edge-yolox-320-kd/`, `models/lumix-s5m2-vipnano-v4/`)**
   - License: **BSD-3-Clause** (`https://github.com/pytorch/vision`)
   - The `s5m2_yolox320_vip_v4` and `s5m2_yolox320_kd` architectures are independent PyTorch implementations using `torchvision` MobileNetV2 features; they contain no Ultralytics architecture code or weights (knowledge distillation consumed offline bounding-box predictions only).

3. **Community Research Acknowledgements (no code/binaries vendored)**
   - [`ye602a/FurryKON`](https://github.com/ye602a/FurryKON) — inspiration for the fursuit eye-lock state machine, close-up guard, and color-preserving augmentation design.
   - [`1RHorizon/lumix-s5m2x-ai-af`](https://github.com/1RHorizon/lumix-s5m2x-ai-af) — on-camera VPMN decode contract documentation, `verify_vpmn.py`, and `pack_full_upd.py` reference.
   - [`doubleloves/lumix-s5m2x-research`](https://github.com/doubleloves/lumix-s5m2x-research) — LUMIX container, VIPNano-DI, and vendor PTP protocol research.
   - Panasonic and LUMIX are trademarks of Panasonic Holdings Corporation. This project is independent and unaffiliated with Panasonic.
