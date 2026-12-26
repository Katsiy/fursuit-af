"""S5M2 VIPNano-DI Pool-Compliant (<677KB) 320x212 KD+QAT Fursuit Detector + Auto-Packager.

Upgrades over s5m2_yolox_320_vip.py to strictly satisfy ALL S5M2 VIPNano-DI hardware limits:
- Input : 320x256 (320x212 active 3:2 frame + 22px black bars top/bottom, NV12 4:2:0 simulated)
- Output: [B, 7, 1680] -> 40x32 (s=8) + 20x16 (s=16) + 10x8 (s=32)
          channels = [dx, dy, log(w/s), log(h/s), obj, cls0(head), cls1(eye)]
- Hardware Budget Compliance:
  1. Activation Pool <= 677,376 B (661.5 KB): replaces MobileNetV2's 160x128/80x64 6x-expansion
     layers (features[:5], which peaked at 3920 KB) with a slim no-expansion stem (3->16->32->32),
     while retaining ImageNet-pretrained mobilenet_v2.features[5:14] at 40x32 & 20x16.
  2. Exact Zero-Error Input Folding: removes ImageNet mean-subtraction before Conv1 (feeds [0,1]
     directly into BN-normalized slim stem), so folding /255.0 into Conv1 has ~1e-6 numerical diff.
  3. Coef Budget <= 1.04 MB INT8 (~0.84M params / ~0.81 MB INT8).
  4. Auto-packages weights/vipnano_pkg/ (deploy ONNX, 120-img NV12 calib set, inputmeta.yml,
     and VIPNANO_AUDIT_REPORT.md) automatically right after training finishes.

Usage:
    # 1. Train + auto-export & audit VIPNano-DI package (~7-9 min on RTX 3070 Ti)
    python s5m2_yolox_320_vip.py --epochs 120 --eye-weight 1.5

    # 2. Re-run VIPNano-DI packaging & audit only (without retraining)
    python s5m2_yolox_320_vip.py --package-only

    # 3. Live-test directly on S5M2 over USB-C
    python s5m2_yolox_320_vip.py --usb-test
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"

IMG_W, IMG_H = 320, 256
ACTIVE_W, ACTIVE_H = 320, 212
PAD_Y = (IMG_H - ACTIVE_H) // 2  # 22 px top & bottom
STRIDES = (8, 16, 32)
SAFE_POOL_BYTES = 677_376
COEF_BUDGET_BYTES = int(1.04 * 1024 * 1024)
VIPNANO_SAFE_OPS = {
    "Conv",
    "BatchNormalization",
    "Relu",
    "Clip",
    "Add",
    "Concat",
    "Resize",
    "Upsample",
    "Reshape",
    "Flatten",
    "Constant",
    "Shape",
    "Gather",
    "Unsqueeze",
    "Cast",
    "Slice",
}


def simulate_nv12_bgr(bgr: np.ndarray) -> np.ndarray:
    """Simulate 4:2:0 NV12 chroma subsampling used by S5M2 VIPNano-DI."""
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)


def letterbox_s5m2(bgr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Scale image to fit 320x212 and pad into 320x256 (22px top/bottom bars)."""
    oh, ow = bgr.shape[:2]
    scale = min(ACTIVE_W / ow, ACTIVE_H / oh)
    nw, nh = int(round(ow * scale)), int(round(oh * scale))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    dx = (IMG_W - nw) // 2
    dy = PAD_Y + (ACTIVE_H - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    canvas = simulate_nv12_bgr(canvas)
    return canvas, scale, float(dx), float(dy)


def _eye_in_head_xywh(eye: tuple[float, float, float, float], head: tuple[float, float, float, float]) -> bool:
    ex, ey, _, _ = eye
    hx, hy, hw, hh = head
    return (hx - hw * 0.62 <= ex <= hx + hw * 0.62) and (hy - hh * 0.62 <= ey <= hy + hh * 0.62)


class FursuitS5M2KDDataset(Dataset):
    """RAM-cached dataset with optional 640px teacher soft predictions for knowledge distillation."""

    def __init__(
        self,
        split: str,
        augment: bool = False,
        cache_max_side: int = 640,
        teacher_weights: Path | None = None,
        teacher_conf: float = 0.22,
    ) -> None:
        self.img_dir = DATASET_DIR / "images" / split
        self.lbl_dir = DATASET_DIR / "labels" / split
        self.augment = augment
        self.cache: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.neg_count = 0

        teacher = None
        if teacher_weights is not None and teacher_weights.exists():
            from ultralytics import YOLO

            teacher = YOLO(str(teacher_weights))
            print(f"[KD] Precomputing 640px teacher soft targets for '{split}' using {teacher_weights.name}...")

        img_paths = sorted(self.img_dir.glob("*.jpg"))
        for idx, img_p in enumerate(img_paths, start=1):
            lbl_p = self.lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                continue
            bgr = cv2.imdecode(np.fromfile(str(img_p), dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            oh, ow = bgr.shape[:2]
            scale = min(1.0, cache_max_side / max(oh, ow))
            if scale < 1.0:
                bgr = cv2.resize(bgr, (int(round(ow * scale)), int(round(oh * scale))), interpolation=cv2.INTER_AREA)
                oh, ow = bgr.shape[:2]

            gt_boxes = []
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    c = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])
                    gt_boxes.append([c, xc * ow, yc * oh, bw * ow, bh * oh])
            gt_arr = np.array(gt_boxes, dtype=np.float32) if gt_boxes else np.zeros((0, 5), dtype=np.float32)
            if len(gt_arr) == 0:
                self.neg_count += 1

            # Precompute teacher soft boxes ONLY on positive images (never inject false teacher boxes into negatives)
            t_boxes = []
            if teacher is not None and len(gt_arr) > 0:
                res = teacher.predict(bgr, conf=teacher_conf, device=0, verbose=False)[0]
                if res.boxes is not None and len(res.boxes) > 0:
                    heads = []
                    eyes = []
                    for cid, cf, xywh in zip(
                        res.boxes.cls.tolist(),
                        res.boxes.conf.tolist(),
                        res.boxes.xywh.tolist(),
                    ):
                        item = (int(cid), float(xywh[0]), float(xywh[1]), float(xywh[2]), float(xywh[3]), float(cf))
                        if item[0] == 0:
                            heads.append(item)
                        else:
                            eyes.append(item)
                    for h_item in heads:
                        t_boxes.append(list(h_item))
                    for e_item in eyes:
                        if not heads or any(_eye_in_head_xywh(e_item[1:5], h_item[1:5]) for h_item in heads):
                            t_boxes.append(list(e_item))

            t_arr = np.array(t_boxes, dtype=np.float32) if t_boxes else np.zeros((0, 6), dtype=np.float32)
            self.cache.append((bgr, gt_arr, t_arr))

            if teacher is not None and (idx % 100 == 0 or idx == len(img_paths)):
                print(f"  [KD] Teacher cache: {idx}/{len(img_paths)}")

        if not self.cache:
            raise SystemExit(f"No samples found in {self.img_dir}. Run train.py once first to create train/val split.")

    def __len__(self) -> int:
        return len(self.cache)

    @staticmethod
    def _transform_boxes(
        arr: np.ndarray,
        scale: float,
        dx: float,
        dy: float,
    ) -> np.ndarray:
        if len(arr) == 0:
            return arr
        arr[:, 1] = arr[:, 1] * scale + dx
        arr[:, 2] = arr[:, 2] * scale + dy
        arr[:, 3] = arr[:, 3] * scale
        arr[:, 4] = arr[:, 4] * scale
        valid = (
            (arr[:, 3] >= 2.0)
            & (arr[:, 4] >= 2.0)
            & (arr[:, 1] > 0)
            & (arr[:, 1] < IMG_W)
            & (arr[:, 2] > 0)
            & (arr[:, 2] < IMG_H)
        )
        return arr[valid]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bgr_src, gt_src, t_src = self.cache[idx]
        bgr = bgr_src.copy()
        gt = gt_src.copy()
        t_boxes = t_src.copy()
        oh, ow = bgr.shape[:2]

        if self.augment:
            # Random horizontal flip
            if random.random() < 0.5:
                bgr = cv2.flip(bgr, 1)
                if len(gt):
                    gt[:, 1] = ow - gt[:, 1]
                if len(t_boxes):
                    t_boxes[:, 1] = ow - t_boxes[:, 1]
            # Random scale jitter (includes zoom-out to train smaller 8-14px eyes)
            if random.random() < 0.65:
                sc = random.uniform(0.65, 1.18)
                nh, nw = max(32, int(oh * sc)), max(32, int(ow * sc))
                bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
                if len(gt):
                    gt[:, 1:5] *= sc
                if len(t_boxes):
                    t_boxes[:, 1:5] *= sc
                oh, ow = nh, nw
            # Brightness / contrast jitter (mild, preserves fursuit eye colors per FurryKON)
            if random.random() < 0.6:
                alpha = random.uniform(0.75, 1.25)
                beta = random.uniform(-18, 18)
                bgr = np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        canvas, scale, dx, dy = letterbox_s5m2(bgr)
        gt = self._transform_boxes(gt, scale, dx, dy)
        t_boxes = self._transform_boxes(t_boxes, scale, dx, dy)

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        return torch.from_numpy(rgb), torch.from_numpy(gt), torch.from_numpy(t_boxes)


def collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    imgs = torch.stack([b[0] for b in batch], dim=0)
    gts = [b[1] for b in batch]
    ts = [b[2] for b in batch]
    return imgs, gts, ts


def fake_quant_uint8_ste(x: torch.Tensor) -> torch.Tensor:
    """Straight-through estimator simulating VIPNano-DI UINT8 AFFINE_ASYMMETRIC quantization."""
    with torch.no_grad():
        xmin = x.amin(dim=(1, 2), keepdim=True)
        xmax = x.amax(dim=(1, 2), keepdim=True)
        scale = (xmax - xmin).clamp(min=1e-5) / 255.0
        xq = torch.round((x - xmin) / scale).clamp(0.0, 255.0) * scale + xmin
    return x + (xq - x).detach()


class ConvBNAct(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1, g: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.ReLU6(inplace=True)  # ReLU6 bounds activation range for clean INT8 quantization

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DWConv(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1) -> None:
        super().__init__()
        self.dw = ConvBNAct(c1, c1, k, s, g=c1)
        self.pw = ConvBNAct(c1, c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class ResBlock(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.m = nn.Sequential(DWConv(c, c, 3, 1), DWConv(c, c, 3, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.m(x)


class S5M2YoloX320VIP(nn.Module):
    """VIPNano-DI v2 (pool ~600KB, VPMN <=1.375MB) Slim-Stem(12->24->32) + MV2(5:14) + 64ch PAN-FPN."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.qat_enabled = False

        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        mv2 = mobilenet_v2(weights=weights)

        # Pool-safe slim stem v2 (cuts stem_early.0 output from 320KB to 240KB -> real pool ~600KB):
        # - stem_early[0]: Conv 3->12 s=2 (240KB in + 240KB out = 480KB pair <= 661.5KB safe pool)
        # - stem_early[1]: DWConv 12->24 s=2 (240KB->60KB->120KB)
        # - stem_early[2]: DWConv 24->32 s=2 (120KB->30KB->40KB) -> [B, 32, 32, 40] (stride 8)
        self.stem_early = nn.Sequential(
            ConvBNAct(3, 12, 3, 2),
            DWConv(12, 24, 3, 2),
            DWConv(24, 32, 3, 2),
        )
        # Keep ImageNet-pretrained MobileNetV2 stages at stride 8 (40x32) and stride 16 (20x16):
        self.mv2_c3 = nn.Sequential(*mv2.features[5:7])    # -> [B, 32, 32, 40]
        self.stage4 = nn.Sequential(*mv2.features[7:14])   # -> [B, 96, 16, 20]
        # Compact stride-32 stage (aligned to 8-channel multiples for VIPNano-DI):
        self.stage5 = nn.Sequential(
            DWConv(96, 128, 3, 2),                         # -> [B, 128, 8, 10] (stride 32)
            ResBlock(128),
            ConvBNAct(128, 96, 1, 1),
        )

        # Compact 64ch PAN-FPN
        self.lat4 = ConvBNAct(96, 64, 1, 1)
        self.lat3 = ConvBNAct(32, 64, 1, 1)
        self.fpn4 = DWConv(96 + 64, 64, 3, 1)
        self.fpn3 = DWConv(64 + 64, 64, 3, 1)
        self.down3 = DWConv(64, 64, 3, 2)
        self.pan4 = DWConv(64 + 64, 64, 3, 1)
        self.down4 = DWConv(64, 64, 3, 2)
        self.pan5 = DWConv(96 + 64, 64, 3, 1)

        # Decoupled YOLOX heads (64ch)
        self.reg_stems = nn.ModuleList([nn.Sequential(DWConv(64, 64, 3, 1), DWConv(64, 64, 3, 1)) for _ in range(3)])
        self.cls_stems = nn.ModuleList([nn.Sequential(DWConv(64, 64, 3, 1), DWConv(64, 64, 3, 1)) for _ in range(3)])
        self.reg_preds = nn.ModuleList([nn.Conv2d(64, 4, 1) for _ in range(3)])
        self.obj_preds = nn.ModuleList([nn.Conv2d(64, 1, 1) for _ in range(3)])
        self.cls_preds = nn.ModuleList([nn.Conv2d(64, num_classes, 1) for _ in range(3)])

        prior_bias = -math.log((1 - 0.01) / 0.01)
        for m in self.obj_preds:
            nn.init.constant_(m.bias, prior_bias)
        for m in self.cls_preds:
            nn.init.constant_(m.bias, prior_bias)

    def freeze_pretrained_stages(self, freeze: bool) -> None:
        """Freeze only pretrained mv2_c3 & stage4 during warmup so random stem_early adapts first."""
        for mod in (self.mv2_c3, self.stage4):
            for p in mod.parameters():
                p.requires_grad = not freeze

    def forward(self, x: torch.Tensor, return_stem: bool = False):
        # No mean subtraction before Conv1 -> folding /255.0 into Conv1 has exact 0.0 border error!
        stem_feat = self.stem_early(x)         # 40x32, 32ch
        c3 = self.mv2_c3(stem_feat)            # 40x32, 32ch
        c4 = self.stage4(c3)                   # 20x16, 96ch
        c5 = self.stage5(c4)                   # 10x8, 96ch

        p4 = self.fpn4(torch.cat([F.interpolate(c5, size=c4.shape[2:], mode="nearest"), self.lat4(c4)], dim=1))
        p3 = self.fpn3(torch.cat([F.interpolate(p4, size=c3.shape[2:], mode="nearest"), self.lat3(c3)], dim=1))
        n4 = self.pan4(torch.cat([self.down3(p3), p4], dim=1))
        n5 = self.pan5(torch.cat([self.down4(n4), c5], dim=1))

        outs = []
        for i, feat in enumerate((p3, n4, n5)):
            rf = self.reg_stems[i](feat)
            cf = self.cls_stems[i](feat)
            reg = self.reg_preds[i](rf)
            obj = self.obj_preds[i](rf)
            cls = self.cls_preds[i](cf)
            out = torch.cat([reg, obj, cls], dim=1)  # [B, 7, H, W]
            outs.append(out.flatten(2))              # [B, 7, H*W]
        y = torch.cat(outs, dim=2)                   # [B, 7, 1680]
        if self.qat_enabled and self.training:
            y = fake_quant_uint8_ste(y)
        if return_stem:
            return y, stem_feat
        return y


class S5M2YoloX320VIPDeploy(nn.Module):
    """Inference-only wrapper with BN + /255.0 folded into first Conv2d (expects [0, 255] raw RGB)."""

    def __init__(self, base: S5M2YoloX320VIP, transpose_out: bool = True) -> None:
        super().__init__()
        self.transpose_out = transpose_out
        self.stem_early = copy.deepcopy(base.stem_early)
        self.mv2_c3 = copy.deepcopy(base.mv2_c3)
        self.stage4 = copy.deepcopy(base.stage4)
        self.stage5 = copy.deepcopy(base.stage5)
        self.lat4 = copy.deepcopy(base.lat4)
        self.lat3 = copy.deepcopy(base.lat3)
        self.fpn4 = copy.deepcopy(base.fpn4)
        self.fpn3 = copy.deepcopy(base.fpn3)
        self.down3 = copy.deepcopy(base.down3)
        self.pan4 = copy.deepcopy(base.pan4)
        self.down4 = copy.deepcopy(base.down4)
        self.pan5 = copy.deepcopy(base.pan5)
        self.reg_stems = copy.deepcopy(base.reg_stems)
        self.cls_stems = copy.deepcopy(base.cls_stems)
        self.reg_preds = copy.deepcopy(base.reg_preds)
        self.obj_preds = copy.deepcopy(base.obj_preds)
        self.cls_preds = copy.deepcopy(base.cls_preds)
        self._fold_first_conv_scale_255()

    @torch.no_grad()
    def _fold_first_conv_scale_255(self) -> None:
        first_block: ConvBNAct = self.stem_early[0]
        conv = first_block.conv
        bn = first_block.bn

        w = conv.weight.detach().clone()
        b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(w.shape[0], device=w.device)
        inv_std = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
        w_fused = w * inv_std.view(-1, 1, 1, 1)
        b_fused = (b - bn.running_mean.detach()) * inv_std + bn.bias.detach()

        # Fold x / 255.0 cleanly (zero-padding is scale-invariant -> exact numerical equivalence!)
        w_final = w_fused / 255.0
        new_conv = nn.Conv2d(
            conv.in_channels,
            conv.out_channels,
            conv.kernel_size,
            conv.stride,
            conv.padding,
            conv.dilation,
            conv.groups,
            bias=True,
        ).to(w.device)
        new_conv.weight.copy_(w_final)
        new_conv.bias.copy_(b_fused)
        first_block.conv = new_conv
        first_block.bn = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c3 = self.mv2_c3(self.stem_early(x))
        c4 = self.stage4(c3)
        c5 = self.stage5(c4)

        p4 = self.fpn4(torch.cat([F.interpolate(c5, size=c4.shape[2:], mode="nearest"), self.lat4(c4)], dim=1))
        p3 = self.fpn3(torch.cat([F.interpolate(p4, size=c3.shape[2:], mode="nearest"), self.lat3(c3)], dim=1))
        n4 = self.pan4(torch.cat([self.down3(p3), p4], dim=1))
        n5 = self.pan5(torch.cat([self.down4(n4), c5], dim=1))

        outs = []
        for i, feat in enumerate((p3, n4, n5)):
            rf = self.reg_stems[i](feat)
            cf = self.cls_stems[i](feat)
            reg = self.reg_preds[i](rf)
            obj = self.obj_preds[i](rf)
            cls = self.cls_preds[i](cf)
            out = torch.cat([reg, obj, cls], dim=1)
            outs.append(out.flatten(2))
        y = torch.cat(outs, dim=2)  # [B, 7, 1680]
        # Vivante NBG reverses ONNX dim order: [1, 1680, 7] -> NBG dim_size=[7, 1680, 1]
        # matching camera hm_d_nw_* and GH7_AI.NB output_table descriptors.
        return y.permute(0, 2, 1) if self.transpose_out else y


def audit_activation_pool(model: nn.Module, dummy: torch.Tensor) -> dict:
    """Measure every leaf layer's INT8 output bytes and estimate peak concurrent working pool."""
    records: list[tuple[str, tuple[int, ...], int, int]] = []
    hooks = []

    def make_hook(name: str):
        def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            if not isinstance(out, torch.Tensor):
                return
            in_bytes = sum(int(t.numel()) for t in inp if isinstance(t, torch.Tensor))
            out_bytes = int(out.numel())
            records.append((name, tuple(out.shape), in_bytes, out_bytes))
        return _hook

    for name, mod in model.named_modules():
        if len(list(mod.children())) == 0 and not isinstance(mod, nn.Identity):
            hooks.append(mod.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        _ = model(dummy)

    for h in hooks:
        h.remove()

    top_layers = sorted(records, key=lambda r: r[2] + r[3], reverse=True)[:12]
    max_single = max((r[3] for r in records), default=0)
    max_pair = max((r[2] + r[3] for r in records), default=0)
    # Conservative global upper bound: max_pair + FPN skip tensors (c3=40KB, c4=30KB, c5=7.5KB)
    skip_overhead = 32 * 32 * 40 + 96 * 16 * 20 + 96 * 8 * 10
    est_peak_pool = max_pair + skip_overhead

    # Stage-aware live pool (during stem_early, c3/c4/c5 do not exist yet!)
    stage_live_peak = 0
    for name, _shp, in_b, out_b in records:
        if name.startswith("stem_early"):
            live = in_b + out_b
        elif name.startswith("mv2_c3"):
            live = in_b + out_b + 32 * 32 * 40
        else:
            live = in_b + out_b + skip_overhead
        if live > stage_live_peak:
            stage_live_peak = live

    return {
        "max_single_bytes": max_single,
        "max_pair_bytes": max_pair,
        "skip_overhead_bytes": skip_overhead,
        "est_peak_pool_bytes": est_peak_pool,
        "stage_live_peak_bytes": stage_live_peak,
        "fits_safe_pool": est_peak_pool <= SAFE_POOL_BYTES,
        "top_layers": top_layers,
    }


def export_calibration_set(out_dir: Path, count: int = 120, seed: int = 42) -> dict:
    """Export stratified 320x256 NV12-simulated calibration JPEGs + Acuity dataset.txt & inputmeta.yml."""
    calib_dir = out_dir / "calib_imgs"
    calib_dir.mkdir(parents=True, exist_ok=True)
    for old in calib_dir.glob("*.jpg"):
        old.unlink()

    img_dir = DATASET_DIR / "images" / "train"
    lbl_dir = DATASET_DIR / "labels" / "train"
    pos_imgs: list[Path] = []
    neg_imgs: list[Path] = []
    for p in sorted(img_dir.glob("*.jpg")):
        lp = lbl_dir / f"{p.stem}.txt"
        if not lp.exists():
            continue
        if lp.stat().st_size == 0:
            neg_imgs.append(p)
        else:
            pos_imgs.append(p)

    rng = random.Random(seed)
    rng.shuffle(pos_imgs)
    rng.shuffle(neg_imgs)

    target_neg = min(len(neg_imgs), max(1, int(round(count * 0.25))))
    target_pos = min(len(pos_imgs), count - target_neg)
    selected = pos_imgs[:target_pos] + neg_imgs[:target_neg]
    rng.shuffle(selected)

    lines = []
    for idx, src_p in enumerate(selected, start=1):
        bgr = cv2.imdecode(np.fromfile(str(src_p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        canvas, _, _, _ = letterbox_s5m2(bgr)
        dst = calib_dir / f"calib_{idx:03d}.jpg"
        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if ok:
            dst.write_bytes(buf.tobytes())
            lines.append(f"calib_imgs/{dst.name}")

    (out_dir / "dataset.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    inputmeta = """# Vivante Acuity / Pegasus inputmeta template for S5M2 VIPNano-DI (hw_target=0x84)
# Note: /255.0 scale is ALREADY folded into the first Conv2d of s5m2_yolox320_vip_deploy.onnx.
# This deploy ONNX expects [0, 255] raw RGB (or NV12 converted to RGB in VIP preproc) with scale=1.0, mean=0.0.
input_meta:
  databases:
  - path: dataset.txt
    type: TEXT
    ports:
    - lid: input
      category: image
      dtype: uint8
      sparse: false
      tensor_name: input
      shape:
      - 1
      - 3
      - 256
      - 320
      fitting: scale
      preprocess:
        reverse_channel: false
        mean:
        - 0.0
        - 0.0
        - 0.0
        scale:
        - 1.0
        - 1.0
        - 1.0
        preproc_node_params:
          add_preproc_node: true
          preproc_type: IMAGE_NV12
          preproc_image_size:
          - 320
          - 256
          preproc_crop:
            enable_preproc_crop: false
          preproc_perm:
          - 0
          - 1
          - 2
          - 3
      redirect_to_output: false
"""
    (out_dir / "inputmeta.yml").write_text(inputmeta, encoding="utf-8")
    return {"total": len(lines), "pos": target_pos, "neg": target_neg}


def build_vipnano_package(weights_path: Path, calib_count: int = 120) -> None:
    """Fold /255.0 + BN, audit INT8 pool & ONNX ops, export deploy ONNX + calib set + report."""
    import onnx

    out_dir = ROOT / "weights" / "vipnano_pkg"
    out_dir.mkdir(parents=True, exist_ok=True)

    base = S5M2YoloX320VIP(num_classes=2, pretrained=False).eval()
    base.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    deploy = S5M2YoloX320VIPDeploy(base).eval()

    test_in_01 = torch.rand(1, 3, IMG_H, IMG_W)
    with torch.no_grad():
        y_base = base(test_in_01)
        y_dep = deploy(test_in_01 * 255.0)
    y_ref = y_base.permute(0, 2, 1) if deploy.transpose_out else y_base
    max_diff = float((y_ref - y_dep).abs().max().item())
    n_params = sum(p.numel() for p in deploy.parameters())

    pool_info = audit_activation_pool(deploy, test_in_01 * 255.0)

    onnx_path = out_dir / "s5m2_yolox320_vip_deploy.onnx"
    out_name = "output_1680x7" if deploy.transpose_out else "output_7x1680"
    torch.onnx.export(
        deploy,
        test_in_01 * 255.0,
        str(onnx_path),
        input_names=["input"],
        output_names=[out_name],
        opset_version=13,
        dynamo=False,
        do_constant_folding=True,
    )

    m_onnx = onnx.load(str(onnx_path))
    onnx.checker.check_model(m_onnx)
    ops = sorted({n.op_type for n in m_onnx.graph.node})
    unsupported = [op for op in ops if op not in VIPNANO_SAFE_OPS]
    in_shape = [d.dim_value for d in m_onnx.graph.input[0].type.tensor_type.shape.dim]
    out_shape = [d.dim_value for d in m_onnx.graph.output[0].type.tensor_type.shape.dim]

    calib_info = export_calibration_set(out_dir, count=calib_count)

    pool_status = "PASS (<= 677 KB)" if pool_info["fits_safe_pool"] else "WARNING (> 677 KB)"
    coef_status = "PASS (<= 1.04 MB)" if n_params <= COEF_BUDGET_BYTES else "WARNING (> 1.04 MB)"

    lines = [
        "# S5M2 VIPNano-DI 部署包自检报告 (Slim-Stem Pool-Compliant)",
        "",
        f"- **源权重**: `{weights_path.name}`",
        f"- **部署 ONNX**: `weights/vipnano_pkg/{onnx_path.name}` (输入 `[0, 255]` 原始 RGB，已将 `/255.0` 与首层 BN 零误差折叠进首层 Conv)",
        f"- **折叠数值误差 (max abs diff)**: `{max_diff:.2e}`",
        f"- **静态张量契约**: input `{in_shape}` -> output `{out_shape}` (预期 NBG `output_table.dims = [7, 1680, 1]`)",
        f"- **参数量 / 估算 INT8 权重**: `{n_params:,}` ({n_params / 1024 / 1024:.2f} MB) -> **{coef_status}**",
        f"- **估算峰值激活内存池 (INT8 保守上界)**: `{pool_info['est_peak_pool_bytes']:,} B` ({pool_info['est_peak_pool_bytes'] / 1024:.1f} KB) vs 安全上限 `677,376 B` (661.5 KB) -> **{pool_status}**",
        f"  - 分阶段真实存活峰值: `{pool_info['stage_live_peak_bytes']:,} B` ({pool_info['stage_live_peak_bytes'] / 1024:.1f} KB)",
        f"  - 最大单层张量: `{pool_info['max_single_bytes']:,} B` ({pool_info['max_single_bytes'] / 1024:.1f} KB)",
        f"  - 最大输入+输出层对: `{pool_info['max_pair_bytes']:,} B` ({pool_info['max_pair_bytes'] / 1024:.1f} KB)",
        f"  - 长驻 FPN 跳连开销 (c3+c4+c5): `{pool_info['skip_overhead_bytes']:,} B` ({pool_info['skip_overhead_bytes'] / 1024:.1f} KB)",
        f"- **ONNX 算子列表 ({len(ops)} 种)**: `{', '.join(ops)}`",
        f"- **非常规/待确认算子**: `{', '.join(unsupported) if unsupported else '无（全部在保守白名单内）'}`",
        f"- **量化校准集**: `{calib_info['total']}` 张 320x256 NV12 模拟图（正样本 `{calib_info['pos']}` + 负样本 `{calib_info['neg']}`），已生成 `dataset.txt` 与 `inputmeta.yml`",
        "",
        "## 峰值内存 Top-10 层（INT8 估算）",
        "",
        "| 层名 | 输出形状 | 输入+输出估算 (KB) |",
        "| :--- | :--- | :--- |",
    ]
    for name, shp, in_b, out_b in pool_info["top_layers"][:10]:
        lines.append(f"| `{name}` | `{list(shp)}` | `{(in_b + out_b) / 1024:.1f} KB` |")

    report_path = out_dir / "VIPNANO_AUDIT_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[:15]))
    print(f"\nFull report saved to: {report_path}")


def make_grid(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs, ys, ss = [], [], []
    for s in STRIDES:
        gw, gh = IMG_W // s, IMG_H // s
        gy, gx = torch.meshgrid(torch.arange(gh, device=device), torch.arange(gw, device=device), indexing="ij")
        xs.append(gx.reshape(-1).float())
        ys.append(gy.reshape(-1).float())
        ss.append(torch.full((gh * gw,), float(s), device=device))
    return torch.cat(xs), torch.cat(ys), torch.cat(ss)


def decode_predictions(
    raw: torch.Tensor,
    gx: torch.Tensor,
    gy: torch.Tensor,
    gs: torch.Tensor,
    sim_uint8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if sim_uint8:
        xmin = raw.amin(dim=(1, 2), keepdim=True)
        xmax = raw.amax(dim=(1, 2), keepdim=True)
        scale = (xmax - xmin).clamp(min=1e-5) / 255.0
        raw = torch.round((raw - xmin) / scale).clamp(0.0, 255.0) * scale + xmin

    p = raw.permute(0, 2, 1)  # [B, 1680, 7]
    cx = (p[..., 0] + gx) * gs
    cy = (p[..., 1] + gy) * gs
    bw = torch.exp(p[..., 2].clamp(-4.0, 4.0)) * gs
    bh = torch.exp(p[..., 3].clamp(-4.0, 4.0)) * gs
    boxes = torch.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], dim=-1)
    obj = torch.sigmoid(p[..., 4:5])
    cls = torch.sigmoid(p[..., 5:7])
    return boxes, obj * cls


def box_ciou_pair(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """Compute CIoU between paired xyxy boxes for tighter small-eye localization."""
    inter_x1 = torch.maximum(b1[:, 0], b2[:, 0])
    inter_y1 = torch.maximum(b1[:, 1], b2[:, 1])
    inter_x2 = torch.minimum(b1[:, 2], b2[:, 2])
    inter_y2 = torch.minimum(b1[:, 3], b2[:, 3])
    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

    w1 = (b1[:, 2] - b1[:, 0]).clamp(min=1e-4)
    h1 = (b1[:, 3] - b1[:, 1]).clamp(min=1e-4)
    w2 = (b2[:, 2] - b2[:, 0]).clamp(min=1e-4)
    h2 = (b2[:, 3] - b2[:, 1]).clamp(min=1e-4)
    union = w1 * h1 + w2 * h2 - inter + 1e-6
    iou = inter / union

    cx1, cy1 = (b1[:, 0] + b1[:, 2]) * 0.5, (b1[:, 1] + b1[:, 3]) * 0.5
    cx2, cy2 = (b2[:, 0] + b2[:, 2]) * 0.5, (b2[:, 1] + b2[:, 3]) * 0.5
    rho2 = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2

    enc_x1 = torch.minimum(b1[:, 0], b2[:, 0])
    enc_y1 = torch.minimum(b1[:, 1], b2[:, 1])
    enc_x2 = torch.maximum(b1[:, 2], b2[:, 2])
    enc_y2 = torch.maximum(b1[:, 3], b2[:, 3])
    c2 = ((enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2).clamp(min=1e-6)

    v = (4.0 / (math.pi ** 2)) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)) ** 2
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + 1e-6)
    return iou - (rho2 / c2 + alpha * v)


def _match_anchors(
    xc: float,
    yc: float,
    w: float,
    h: float,
    grid_cx: torch.Tensor,
    grid_cy: torch.Tensor,
    gs: torch.Tensor,
) -> torch.Tensor:
    x1, y1, x2, y2 = xc - w * 0.5, yc - h * 0.5, xc + w * 0.5, yc + h * 0.5
    max_side = max(w, h)
    if max_side < 28:
        scale_ok = gs == 8.0
    elif max_side < 72:
        scale_ok = (gs == 8.0) | (gs == 16.0)
    else:
        scale_ok = (gs == 16.0) | (gs == 32.0)

    radius = 1.5 * gs
    in_center = (torch.abs(grid_cx - xc) <= radius) & (torch.abs(grid_cy - yc) <= radius)
    in_box = (grid_cx >= x1) & (grid_cx <= x2) & (grid_cy >= y1) & (grid_cy <= y2)
    pos_mask = scale_ok & (in_center | in_box)
    if not pos_mask.any():
        dist = (grid_cx - xc) ** 2 + (grid_cy - yc) ** 2
        dist = torch.where(scale_ok, dist, torch.full_like(dist, 1e12))
        return torch.argmin(dist).unsqueeze(0)
    return torch.nonzero(pos_mask, as_tuple=False).squeeze(1)


def compute_loss_kd(
    raw: torch.Tensor,
    gt_targets: list[torch.Tensor],
    teacher_targets: list[torch.Tensor],
    gx: torch.Tensor,
    gy: torch.Tensor,
    gs: torch.Tensor,
    eye_weight: float = 2.2,
    kd_weight: float = 0.35,
) -> torch.Tensor:
    device = raw.device
    B = raw.shape[0]
    p = raw.permute(0, 2, 1)  # [B, 1680, 7]

    cx_p = (p[..., 0] + gx) * gs
    cy_p = (p[..., 1] + gy) * gs
    bw_p = torch.exp(p[..., 2].clamp(-4.0, 4.0)) * gs
    bh_p = torch.exp(p[..., 3].clamp(-4.0, 4.0)) * gs
    pred_xyxy = torch.stack([cx_p - bw_p * 0.5, cy_p - bh_p * 0.5, cx_p + bw_p * 0.5, cy_p + bh_p * 0.5], dim=-1)

    grid_cx = (gx + 0.5) * gs
    grid_cy = (gy + 0.5) * gs

    obj_t = torch.zeros((B, 1680), device=device)
    obj_w = torch.ones((B, 1680), device=device)
    cls_losses = []
    iou_losses = []
    num_pos = 0.0

    # 1. Ground-truth supervision (with eye_weight boost)
    for b in range(B):
        gt = gt_targets[b].to(device)
        if gt.numel() == 0:
            continue
        for g in gt:
            cls_id = int(g[0].item())
            xc, yc, w, h = g[1].item(), g[2].item(), g[3].item(), g[4].item()
            pos_idx = _match_anchors(xc, yc, w, h, grid_cx, grid_cy, gs)
            cw = eye_weight if cls_id == 1 else 1.0

            gt_box = torch.tensor([xc - w * 0.5, yc - h * 0.5, xc + w * 0.5, yc + h * 0.5], device=device)
            gt_box = gt_box.unsqueeze(0).expand(len(pos_idx), 4)
            cious = box_ciou_pair(pred_xyxy[b, pos_idx], gt_box)
            obj_t[b, pos_idx] = 1.0
            obj_w[b, pos_idx] = torch.maximum(obj_w[b, pos_idx], torch.full_like(obj_w[b, pos_idx], cw))
            iou_losses.append(((1.0 - cious) * cw).sum())

            cls_target = torch.zeros((len(pos_idx), 2), device=device)
            cls_target[:, cls_id] = 1.0
            cls_losses.append(
                F.binary_cross_entropy_with_logits(p[b, pos_idx, 5:7], cls_target, reduction="sum") * cw
            )
            num_pos += len(pos_idx) * cw

    # 2. 640px Teacher Knowledge Distillation (soft boxes + soft confidence)
    if kd_weight > 0.0:
        for b in range(B):
            tb = teacher_targets[b].to(device)
            if tb.numel() == 0:
                continue
            for t in tb:
                cls_id = int(t[0].item())
                xc, yc, w, h, t_conf = t[1].item(), t[2].item(), t[3].item(), t[4].item(), t[5].item()
                pos_idx = _match_anchors(xc, yc, w, h, grid_cx, grid_cy, gs)
                cw = (eye_weight if cls_id == 1 else 1.0) * kd_weight * t_conf

                t_box = torch.tensor([xc - w * 0.5, yc - h * 0.5, xc + w * 0.5, yc + h * 0.5], device=device)
                t_box = t_box.unsqueeze(0).expand(len(pos_idx), 4)
                cious = box_ciou_pair(pred_xyxy[b, pos_idx], t_box)
                soft_obj = min(0.95, max(0.35, t_conf))
                obj_t[b, pos_idx] = torch.maximum(obj_t[b, pos_idx], torch.full_like(obj_t[b, pos_idx], soft_obj))
                iou_losses.append(((1.0 - cious) * cw).sum())

                cls_target = torch.zeros((len(pos_idx), 2), device=device)
                cls_target[:, cls_id] = soft_obj
                cls_losses.append(
                    F.binary_cross_entropy_with_logits(p[b, pos_idx, 5:7], cls_target, reduction="sum") * cw
                )
                num_pos += len(pos_idx) * cw * 0.5

    denom = max(1.0, num_pos)
    raw_obj_bce = F.binary_cross_entropy_with_logits(p[..., 4], obj_t, reduction="none")
    loss_obj = (raw_obj_bce * obj_w).sum() / denom
    loss_iou = (torch.stack(iou_losses).sum() / denom) if iou_losses else torch.tensor(0.0, device=device)
    loss_cls = (torch.stack(cls_losses).sum() / denom) if cls_losses else torch.tensor(0.0, device=device)
    return 5.0 * loss_iou + loss_obj + loss_cls


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> list[int]:
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep = []
    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        a_i = max(0.0, boxes[i, 2] - boxes[i, 0]) * max(0.0, boxes[i, 3] - boxes[i, 1])
        a_r = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(0.0, boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (a_i + a_r - inter + 1e-6)
        order = rest[iou <= iou_thr]
    return keep


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    gx: torch.Tensor,
    gy: torch.Tensor,
    gs: torch.Tensor,
    device: torch.device,
    sim_uint8: bool = False,
    conf_thr: float = 0.25,
) -> dict:
    model.eval()
    stats = {
        0: {"tp": 0, "fp": 0, "gt": 0},
        1: {"tp": 0, "fp": 0, "gt": 0},
    }
    eye_buckets = {
        "large (>=14px)": {"hit": 0, "gt": 0},
        "mid (8-14px)": {"hit": 0, "gt": 0},
        "small (<8px)": {"hit": 0, "gt": 0},
    }
    neg_stats = {"total": 0, "clean": 0, "fp_boxes": 0}

    for imgs, targets, _ in loader:
        imgs = imgs.to(device)
        raw = model(imgs)
        boxes_b, scores_b = decode_predictions(raw, gx, gy, gs, sim_uint8=sim_uint8)
        boxes_np = boxes_b.cpu().numpy()
        scores_np = scores_b.cpu().numpy()

        for b in range(len(targets)):
            gt = targets[b].numpy()
            is_neg_img = len(gt) == 0
            img_fp_boxes = 0
            for cls_id in (0, 1):
                gt_c = gt[gt[:, 0] == cls_id] if len(gt) else np.zeros((0, 5))
                gt_xyxy = np.stack([
                    gt_c[:, 1] - gt_c[:, 3] * 0.5,
                    gt_c[:, 2] - gt_c[:, 4] * 0.5,
                    gt_c[:, 1] + gt_c[:, 3] * 0.5,
                    gt_c[:, 2] + gt_c[:, 4] * 0.5,
                ], axis=-1) if len(gt_c) else np.zeros((0, 4))
                stats[cls_id]["gt"] += len(gt_xyxy)

                sc = scores_np[b, :, cls_id]
                keep_m = sc >= conf_thr
                pb = boxes_np[b, keep_m]
                ps = sc[keep_m]
                keep = nms_numpy(pb, ps, 0.45)
                pb, ps = pb[keep], ps[keep]
                if is_neg_img:
                    img_fp_boxes += len(pb)

                matched_gt = set()
                for box in pb:
                    best_iou, best_j = 0.0, -1
                    for j, gbox in enumerate(gt_xyxy):
                        if j in matched_gt:
                            continue
                        xx1, yy1 = max(box[0], gbox[0]), max(box[1], gbox[1])
                        xx2, yy2 = min(box[2], gbox[2]), min(box[3], gbox[3])
                        inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
                        a1 = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
                        a2 = max(0.0, gbox[2] - gbox[0]) * max(0.0, gbox[3] - gbox[1])
                        iou = inter / (a1 + a2 - inter + 1e-6)
                        if iou > best_iou:
                            best_iou, best_j = iou, j
                    thr = 0.35 if cls_id == 1 else 0.50
                    if best_iou >= thr and best_j >= 0:
                        matched_gt.add(best_j)
                        stats[cls_id]["tp"] += 1
                    else:
                        stats[cls_id]["fp"] += 1

                if cls_id == 1:
                    for j, g in enumerate(gt_c):
                        sz = max(float(g[3]), float(g[4]))
                        key = "large (>=14px)" if sz >= 14.0 else ("mid (8-14px)" if sz >= 8.0 else "small (<8px)")
                        eye_buckets[key]["gt"] += 1
                        if j in matched_gt:
                            eye_buckets[key]["hit"] += 1

            if is_neg_img:
                neg_stats["total"] += 1
                neg_stats["fp_boxes"] += img_fp_boxes
                if img_fp_boxes == 0:
                    neg_stats["clean"] += 1

    out = {"buckets": eye_buckets, "neg": neg_stats}
    for cls_id, name in ((0, "head"), (1, "eye")):
        tp, fp, gt_n = stats[cls_id]["tp"], stats[cls_id]["fp"], stats[cls_id]["gt"]
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, gt_n)
        f1 = 2 * prec * rec / max(1e-6, prec + rec)
        out[name] = {"P": prec, "R": rec, "F1": f1, "tp": tp, "fp": fp, "gt": gt_n}
    return out


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.992) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def run_usb_live_test(args: argparse.Namespace) -> None:
    """Live-test the trained KD+QAT 320x212 model directly on S5M2 over USB-C with telemetry."""
    from fursuit_af_usb import AfTelemetry, Detection, EyeLockTracker, LumixUsbPtp, PtpError

    wpath = Path(args.weights)
    if not wpath.exists():
        raise SystemExit(f"Weights not found: {wpath}. Train first with `python s5m2_yolox_320_vip.py`.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = S5M2YoloX320VIP(num_classes=2, pretrained=False).to(device)
    model.load_state_dict(torch.load(wpath, map_location=device, weights_only=True))
    model.eval()
    gx, gy, gs = make_grid(device)

    cam = LumixUsbPtp()
    print(f"[usb] Connected: VID=0x{cam.vid:04X} PID=0x{cam.pid:04X}")
    cam.open_session()
    cam.start_liveview()

    strict_head_gate = not args.no_strict_head_gate
    tracker = EyeLockTracker(
        acquire_conf=args.conf_acquire,
        track_conf=args.conf_track,
        hold_ms=600.0,
        strict_head_gate=strict_head_gate,
    )
    telemetry = AfTelemetry()
    auto_af = True
    smoothed_pt: tuple[float, float] | None = None
    pending_switch = 0
    last_af_time = 0.0
    last_af_xy: tuple[int, int] | None = None
    min_interval = 1.0 / max(0.5, args.hz)

    win = "S5M2 320x212 KD+QAT Ceiling Test (Space=Pause, ,/.=Eye, R=Auto, Q=Quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    try:
        while True:
            jpg = cam.get_frame()
            if jpg is None:
                time.sleep(0.005)
                continue
            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue

            now = time.monotonic()
            h, w = frame.shape[:2]

            canvas, scale, dx, dy = letterbox_s5m2(frame)
            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
            inp = torch.from_numpy(rgb).unsqueeze(0).to(device)

            with torch.no_grad():
                raw = model(inp)
                boxes_b, scores_b = decode_predictions(raw, gx, gy, gs, sim_uint8=True)
            boxes_np = boxes_b[0].cpu().numpy()
            scores_np = scores_b[0].cpu().numpy()

            dets: list[Detection] = []
            for cls_id in (0, 1):
                sc = scores_np[:, cls_id]
                mask = sc >= args.conf_track
                pb, ps = boxes_np[mask], sc[mask]
                for i in nms_numpy(pb, ps, 0.45):
                    x1 = (pb[i, 0] - dx) / scale
                    y1 = (pb[i, 1] - dy) / scale
                    x2 = (pb[i, 2] - dx) / scale
                    y2 = (pb[i, 3] - dy) / scale
                    dets.append(Detection(cls_id, float(ps[i]), float(x1), float(y1), float(x2), float(y2)))

            sel = tracker.update(dets, now, switch_step=pending_switch)
            pending_switch = 0
            active_det = sel[2] if sel is not None else None
            draw_dets = list(tracker.last_clean_heads) + list(tracker.last_clean_eyes)
            if active_det is not None and active_det not in draw_dets:
                draw_dets.append(active_det)

            for d in draw_dets:
                if d is not active_det and d.conf < args.conf_acquire:
                    continue
                color = (0, 120, 255) if d is active_det else ((80, 210, 90) if d.cls == 0 else (210, 200, 50))
                thick = 3 if d is active_det else 2
                cv2.rectangle(frame, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), color, thick)

            mode_text = "SEARCH"
            af_sent = False
            if sel is not None:
                (tx_px, ty_px), mode_text, _ = sel
                smoothed_pt = (tx_px, ty_px) if smoothed_pt is None else (
                    0.45 * tx_px + 0.55 * smoothed_pt[0],
                    0.45 * ty_px + 0.55 * smoothed_pt[1],
                )
                sx, sy = smoothed_pt
                cv2.drawMarker(frame, (int(sx), int(sy)), (0, 80, 255), cv2.MARKER_CROSS, 20, 2)
                if auto_af and mode_text != "EYE[HOLD]" and (now - last_af_time >= min_interval):
                    nx = int(round(sx * 1000.0 / w))
                    ny = int(round(sy * 1000.0 / h))
                    dist = math.hypot(nx - last_af_xy[0], ny - last_af_xy[1]) if last_af_xy else 9999.0
                    if dist >= args.deadzone or (now - last_af_time >= 0.8):
                        try:
                            cam.touch_af(nx, ny, trigger=True)
                            last_af_time = now
                            last_af_xy = (nx, ny)
                            af_sent = True
                        except PtpError as exc:
                            print(f"[af] error: {exc}")
            else:
                smoothed_pt = None

            telemetry.record(mode_text=mode_text, used_roi=False, event=tracker.last_event, af_sent=af_sent)

            gate_tag = " | Gate:HEAD" if strict_head_gate else ""
            hud = f"S5M2 320 VIP<677K | AF: {'ON' if auto_af else 'PAUSED'} | {mode_text}{gate_tag}"
            cv2.putText(frame, hud, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 220), 2, cv2.LINE_AA)
            cv2.putText(frame, telemetry.hud_line(now), (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 240, 255), 1, cv2.LINE_AA)
            cv2.imshow(win, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                auto_af = not auto_af
            elif key == ord(","):
                pending_switch = -1
            elif key == ord("."):
                pending_switch = 1
            elif key in (ord("r"), ord("R")):
                tracker.reset_to_auto()
    finally:
        telemetry.save_and_print(
            time.monotonic(),
            out_dir=ROOT / "runs" / "telemetry",
            meta={
                "script": "s5m2_yolox_320_vip.py --usb-test",
                "weights": str(wpath.name),
                "strict_head_gate": strict_head_gate,
                "conf_acquire": args.conf_acquire,
                "conf_track": args.conf_track,
                "sim_uint8": True,
                "sim_uint8_mode": "per_frame_minmax",
            },
            save=not args.no_telemetry_save,
        )
        cam.close()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--freeze-epochs", type=int, default=6, help="Warm up slim stem + heads before unfreezing MobileNetV2(5:14)")
    parser.add_argument("--eye-weight", type=float, default=1.8, help="Loss weight multiplier for fursuit_eye")
    parser.add_argument("--kd-weight", type=float, default=0.35, help="640px teacher distillation loss weight")
    parser.add_argument("--stem-kd-weight", type=float, default=0.50, help="Frozen MobileNetV2 features[:5] mimicking loss weight")
    parser.add_argument("--teacher", default=str(ROOT / "weights" / "fursuit_best.pt"), help="640px teacher checkpoint")
    parser.add_argument("--no-kd", action="store_true", help="Disable teacher distillation")
    parser.add_argument("--qat-start-frac", type=float, default=0.70, help="Enable UINT8 fake-quant QAT after this fraction")
    # USB live-test flags
    parser.add_argument("--usb-test", action="store_true", help="Run live S5M2 USB-C test using trained VIP weights")
    parser.add_argument("--package-only", action="store_true", help="Skip training and build/audit weights/vipnano_pkg directly")
    parser.add_argument("--calib-count", type=int, default=120, help="Number of NV12 calibration images to export")
    parser.add_argument("--weights", default=str(ROOT / "weights" / "s5m2_yolox320_vip_v2_best.pt"))
    parser.add_argument("--conf-acquire", type=float, default=0.35)
    parser.add_argument("--conf-track", type=float, default=0.18)
    parser.add_argument("--hz", type=float, default=5.0)
    parser.add_argument("--deadzone", type=float, default=20.0)
    parser.add_argument("--no-strict-head-gate", action="store_true")
    parser.add_argument("--no-telemetry-save", action="store_true")
    args = parser.parse_args()

    if args.usb_test:
        run_usb_live_test(args)
        return

    if args.package_only:
        build_vipnano_package(Path(args.weights), calib_count=args.calib_count)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher_path = None if args.no_kd else Path(args.teacher)
    if teacher_path is not None and not teacher_path.exists():
        print(f"[warn] Teacher not found at {teacher_path}; training without KD.")
        teacher_path = None

    train_ds = FursuitS5M2KDDataset("train", augment=True, teacher_weights=teacher_path)
    val_ds = FursuitS5M2KDDataset("val", augment=False, teacher_weights=None)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, collate_fn=collate_fn, num_workers=0)

    model = S5M2YoloX320VIP(num_classes=2, pretrained=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    est_vpmn_kb = (n_params * 1.55 + 247_040) / 1024
    print(f"S5M2YoloX320VIP v2 ready on {device} | params = {n_params:,} | est. Acuity VPMN = {est_vpmn_kb:.0f} KB (budget <= 1408 KB)")
    print(
        f"Dataset (RAM cached): train={len(train_ds)} (neg={train_ds.neg_count}), "
        f"val={len(val_ds)} (neg={val_ds.neg_count}) | eye_w={args.eye_weight} | kd_w={0.0 if teacher_path is None else args.kd_weight} | stem_kd_w={args.stem_kd_weight}"
    )

    # Training-only frozen ImageNet MobileNetV2.features[:5] teacher for shallow feature mimicking
    teacher_stem = None
    imnet_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    imnet_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    if args.stem_kd_weight > 0.0:
        _mv2_t = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        teacher_stem = nn.Sequential(*_mv2_t.features[:5]).to(device).eval()
        for p in teacher_stem.parameters():
            p.requires_grad = False
        del _mv2_t

    gx, gy, gs = make_grid(device)
    backbone_params = list(model.mv2_c3.parameters()) + list(model.stage4.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * 0.25},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)
    ema = ModelEMA(model, decay=0.992)

    weights_dir = ROOT / "weights"
    weights_dir.mkdir(exist_ok=True)
    best_path = weights_dir / "s5m2_yolox320_vip_v2_best.pt"
    best_score = -1.0
    qat_epoch = max(1, int(args.epochs * args.qat_start_frac))
    t0 = time.monotonic()

    if args.freeze_epochs > 0:
        model.freeze_pretrained_stages(True)

    for ep in range(1, args.epochs + 1):
        if ep == args.freeze_epochs + 1:
            model.freeze_pretrained_stages(False)
            print(f"[epoch {ep}] Unfroze MobileNetV2(5:14) stages (lr={args.lr * 0.25:.1e})")
        if ep == qat_epoch:
            model.qat_enabled = True
            print(f"[epoch {ep}] Enabled UINT8 Asymmetric QAT (straight-through estimator)")

        model.train()
        total_loss = 0.0
        for imgs, gts, ts in train_loader:
            imgs = imgs.to(device)
            if teacher_stem is not None:
                raw, s_stem = model(imgs, return_stem=True)
                with torch.no_grad():
                    t_stem = teacher_stem((imgs - imnet_mean) / imnet_std)
                loss_stem = F.smooth_l1_loss(s_stem, t_stem)
            else:
                raw = model(imgs)
                loss_stem = 0.0
            loss = compute_loss_kd(
                raw,
                gts,
                ts,
                gx,
                gy,
                gs,
                eye_weight=args.eye_weight,
                kd_weight=0.0 if teacher_path is None else args.kd_weight,
            ) + args.stem_kd_weight * loss_stem
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            ema.update(model)
            total_loss += float(loss.item())
        sched.step()

        if ep % 15 == 0 or ep == args.epochs:
            eval_model = ema.ema if ep >= 20 else model
            res = evaluate(eval_model, val_loader, gx, gy, gs, device, sim_uint8=(ep >= qat_epoch))
            score = 0.70 * res["eye"]["F1"] + 0.30 * res["head"]["F1"]
            if score > best_score:
                best_score = score
                torch.save(eval_model.state_dict(), best_path)
            tag = "QAT" if ep >= qat_epoch else "FP32"
            print(
                f"Epoch {ep:3d}/{args.epochs} [{tag}] | loss={total_loss / len(train_loader):.3f} | "
                f"Head P={res['head']['P']:.2f} R={res['head']['R']:.2f} | "
                f"Eye P={res['eye']['P']:.2f} R={res['eye']['R']:.2f} F1={res['eye']['F1']:.2f}"
            )

    print(f"\nTraining done in {time.monotonic() - t0:.1f}s. Evaluating best KD+QAT checkpoint...")
    model.qat_enabled = False
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    fp32_res = evaluate(model, val_loader, gx, gy, gs, device, sim_uint8=False)
    u8_res = evaluate(model, val_loader, gx, gy, gs, device, sim_uint8=True)

    print("\n============= S5M2 VIPNano-DI (320x212 KD+QAT -> [7, 1680]) 摸底报告 =============")
    print(f"FP32  | Head P={fp32_res['head']['P']*100:.1f}% R={fp32_res['head']['R']*100:.1f}% | Eye P={fp32_res['eye']['P']*100:.1f}% R={fp32_res['eye']['R']*100:.1f}% (IoU>=0.35)")
    print(f"UINT8 | Head P={u8_res['head']['P']*100:.1f}% R={u8_res['head']['R']*100:.1f}% | Eye P={u8_res['eye']['P']*100:.1f}% R={u8_res['eye']['R']*100:.1f}% (模拟机内输出量化)")
    neg_u8 = u8_res["neg"]
    if neg_u8["total"] > 0:
        clean_rate = neg_u8["clean"] / neg_u8["total"] * 100.0
        print(
            f"负样本纯净度 (UINT8): {neg_u8['clean']} / {neg_u8['total']} ({clean_rate:.1f}%) 无误检 | "
            f"总误检框: {neg_u8['fp_boxes']}"
        )
    print("\n按 320x212 实际兽眼像素尺寸拆分的检出率 (UINT8):")
    for k, v in u8_res["buckets"].items():
        rate = (v["hit"] / v["gt"] * 100.0) if v["gt"] else 0.0
        print(f"  - {k:15s}: {v['hit']:3d} / {v['gt']:3d}  ({rate:5.1f}%)")
    print("===================================================================================")

    print("\nRunning automatic VIPNano-DI deployment packaging & 677KB pool audit...")
    try:
        build_vipnano_package(best_path, calib_count=args.calib_count)
    except Exception as exc:
        print(f"[warn] Auto-packaging failed: {exc}")


if __name__ == "__main__":
    main()