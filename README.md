# Fursuit Head & Eye AF (`fursuit-af`)

开源兽装（Fursuit）**头部 + 眼部**双类别目标检测开放权重模型套件（类别：`0: fursuit_head`，`1: fursuit_eye`），同时覆盖：
1. **跨品牌/外置端通用高精度模型**（640px `YOLO11n`，ONNX / PyTorch，可用于 PC、手机、Jetson、树莓派及各类相机 HDMI/USB 追焦）；
2. **轻量通用边缘端小模型**（320×256 蒸馏版，ONNX / PyTorch）；
3. **Panasonic LUMIX DC-S5M2 / S5M2X 机内 NPU（VIPNano-DI）专用模型 `v4`**（`VPMN v0x00010014` / `hw_target=0x84`，严格对齐 [`1RHorizon/lumix-s5m2x-ai-af`](https://github.com/1RHorizon/lumix-s5m2x-ai-af) 反汇编实证机内解码契约）。

> [!WARNING]
> **当前发布状态：`v0.1.0-experimental`（Pre-release）**
> - `models/general-yolo11n-640/` 与 `models/edge-yolox-320-kd/` 及 USB-C 联调客户端已完成 **DC-S5M2 USB-C 实机实时追焦验证**。
> - `models/lumix-s5m2-vipnano-v4/network_binary.nb` 已通过 **`inspect_nbg.py` (`0 FAIL, 0 WARN`)**、**`1RHorizon/tools/verify_vpmn.py` (`SH=3 NN=124 TP=39 empty=0 -> PASS`)** 以及 **`TIM-VX v1.1.50` 真实 `topleft` NV12 仿真对齐**，但**尚未在真机 S5M2 上物理实刷验证**。
> - **本仓库不包含任何松下原厂固件、AES 密钥、EEPROM 备份或训练/校准照片**。刷写固件存在变砖风险，请务必提前完成 EEPROM 五区双备份并严格遵循 [`1RHorizon` 刷写手册](https://github.com/1RHorizon/lumix-s5m2x-ai-af/blob/main/docs/FLASHING-GUIDE.md)。

---

## 模型矩阵（3 档可选）

| 模型目录 | 架构 / 输入 | 文件与体积 | 适用场景 | 协议 |
| :--- | :--- | :--- | :--- | :---: |
| **`models/general-yolo11n-640/`** | `YOLO11n` / `640×640` RGB | `fursuit_best.onnx` (`10.2 MB`)<br>`fursuit_best.pt` (`5.2 MB`) | **推荐跨品牌/外置端**：PC、手机、Jetson、USB-C/HDMI 图传追焦（`mAP50=87.3%`, `P=91.5%`, `R=82.2%`, 单帧 ~2.4 ms @RTX 3070 Ti） | **`AGPL-3.0`** |
| **`models/edge-yolox-320-kd/`** | 蒸馏 `YOLOX` / `320×256` RGB | `s5m2_yolox320_kd.onnx` (`3.3 MB`)<br>`s5m2_yolox320_kd_best.pt` (`3.6 MB`) | 轻量边缘端、低算力笔记本/树莓派推理 | `MIT` |
| **`models/lumix-s5m2-vipnano-v4/`** | MobileNetV2-slim + YOLOX / **`320×256` NV12** | `network_binary.nb` (`1,115,072 B`)<br>`network_binary_padded_0x160000.nb` (`1,441,792 B`)<br>`s5m2_yolox320_vip_v4_deploy.onnx` (`2.3 MB`)<br>`s5m2_yolox320_vip_v4_best.pt` (`2.5 MB`) | **Panasonic DC-S5M2 V3.7 / DC-S5M2X V2.7 机内 VIPNano-DI**（`0x00010014`, `hw_target=0x84`, `N=7` 槽位） | `MIT` |

> 注：所有模型基于同一份 **904 张**自建数据集（`train=769, neg=193` / `val=135, neg=34`，含约 25% 难负样本）训练；为保护肖像与返图版权，**原始图片数据集不在本仓库分发**。

---

## `lumix-s5m2-vipnano-v4` 核心指标

- **容器与硬件约束**：
  - `VPMN v0x00010014`、`hw_target=0x84`、`feature_db=0x23`
  - `pool_size = 628,352 B`（远低于已真机点亮的 `762,880 B`）
  - `coef_blocks = 990,528 B`（低于参考上限 `1,042,560 B`）
  - `total = 1,115,072 B`（槽位上限 `1,441,792 B` = `0x160000`，余量 `+326,720 B`）
  - 输出 `[7, 1680, 1]` `UINT8 AFFINE_ASYMM`，**`scale=0.019830, zp=123`**（`~50` Sigmoid 阶梯，落入原厂参考 `0.018..0.025 / 63..125`）
  - `verify_vpmn.py`：`SH=3 NN=124 TP=39 empty=0 -> PASS`
- **`val=135` 精确 `1RHorizon` 解码器**（左上角 `(0,0)` letterbox、内置 `Sigmoid`、无 `+0.5`、`raw[4]==zp` 跳过、`NMS=0.30`、`Top-10/cls`）：

| 阈值 | `v4` `NBG_u8` (`0.01983/123`) | `v4` `FP32` | 负样本纯净度（FP 框） |
| :---: | :---: | :---: | :---: |
| `0.15` | Head `55.2/69.7`, Eye `62.1/70.9` | Head `55.5/69.7`, Eye `62.8/71.4` | `21/34 (28 FP)` |
| `0.30` | Head `81.7/67.8`, Eye `73.4/70.9` | Head `81.7/67.8`, Eye `74.3/71.4` | `28/34 (10 FP)` |
| **`0.70`** | **Head `93.9/61.2`, Eye `84.8/70.4`** | **Head `93.9/61.2`, Eye `84.8/70.4`** | **`34/34 (0 FP)`** |

- **`TIM-VX v1.1.50` 实时 `topleft` NV12 帧对齐**：正样本 `obj corr = 0.997–0.999`，`head IoU = 0.937–0.940`，`eye IoU = 0.893–0.901`；难负样本石雕 `obj raw_u8 = [123, 124]` 零误检。

---

## 快速上手

### 1. 跨平台使用 640px 通用大模型（ONNX）
```bash
pip install onnxruntime opencv-python numpy
```
输入：`[1, 3, 640, 640]` RGB `[0, 1]`；类别 `0: fursuit_head`、`1: fursuit_eye`（标准 Ultralytics YOLO11 输出格式）。

### 2. Panasonic S5M2 / S5M2X USB-C 实时外置追焦（不刷机、零风险）
```bash
pip install pyusb libusb-package onnxruntime opencv-python numpy
# 相机设置：MENU -> 设置 -> USB -> USB 模式 -> PC(Tether)（Windows 需用 Zadig 绑定 WinUSB）
python tools/fursuit_af_usb.py --probe
python tools/fursuit_af_usb.py --onnx models/general-yolo11n-640/fursuit_best.onnx
```

### 3. 审计 S5M2 机内 `.nb` 文件
```bash
python tools/inspect_nbg.py models/lumix-s5m2-vipnano-v4/network_binary.nb
sha256sum -c SHA256SUMS.txt
```

### 4. 若后续准备真机刷入测试
建议放到平时不用的 **`N=7` 冷门槽位**（如 `hm_d_nw_6th` 火车 / `hm_d_nw_7th` 飞机；**勿**放 `1st` `N=9` 或 `4th` `N=8`），避免影响日常人像/猫狗 AF。完整打包与安全流程请参考 [`1RHorizon/lumix-s5m2x-ai-af`](https://github.com/1RHorizon/lumix-s5m2x-ai-af/blob/main/docs/FLASHING-GUIDE.md) 的 `tools/pack_full_upd.py`。

---

## 目录结构

```text
├── models/
│   ├── general-yolo11n-640/        # 通用跨品牌 640px 大模型 (AGPL-3.0)
│   ├── edge-yolox-320-kd/          # 轻量通用 320px 蒸馏小模型 (MIT)
│   └── lumix-s5m2-vipnano-v4/      # S5M2/S5M2X 机内 VIPNano-DI v4 (MIT)
├── tools/
│   ├── inspect_nbg.py              # VPMN 16 段容器与硬件契约审计器
│   └── fursuit_af_usb.py           # USB-C Flow PTP 实时外置追焦客户端
├── scripts/
│   ├── s5m2_yolox_320_vip*.py      # v3/v4 网络与导出脚本
│   ├── s5m2_yolox_320_kd.py        # 320px 蒸馏小模型脚本
│   └── run_acuity_compile.sh       # Acuity 6.0.12 NV12 编译脚本模板
├── docs/
│   └── TIMVX_0X10014_PLAN.md       # 零 NDA TIM-VX v1.1.50 编译 0x00010014 指南
├── MODEL_CARD.md
├── THIRD_PARTY_NOTICES.md
├── LICENSE
└── SHA256SUMS.txt
```

## 致谢
- [`ye602a/FurryKON`](https://github.com/ye602a/FurryKON)：兽装眼部锁定状态机、特写保护与温和亮度/对比度增强设计思路均受其启发。
- [`1RHorizon/lumix-s5m2x-ai-af`](https://github.com/1RHorizon/lumix-s5m2x-ai-af)：S5M2/S5M2X 精确机内解码契约、`verify_vpmn.py`、`pack_full_upd.py` 与 `α=1.50` 锐化思路。
- [`doubleloves/lumix-s5m2x-research`](https://github.com/doubleloves/lumix-s5m2x-research)：LUMIX S5M2X 容器、VIPNano-DI 与 PTP 协议基础研究。
