"""S5M2 VIPNano-DI v3 Trainer + Clamped Fixed-QAT + Auto-Packager (weights/vipnano_pkg_v3/).

Designed directly from the Pass 1+2 diagnostic in V3_IMPROVEMENT_PLAN.md:
1. Output range bounding (ONNX `Clip`, guaranteed VIPNano-DI safe):
   - dx, dy clamped to [-reg_clamp, +reg_clamp] (default +-3.0)
   - log(w/s), log(h/s) clamped to [-2.0, +reg_clamp]
   - obj, cls0, cls1 clamped to [-output_clamp, +output_clamp] (default +-3.0)
   -> Drops Acuity global tf_scale from 0.14632 (22.2 u8 steps) to ~0.02353 (138.2 u8 steps),
      matching camera stock 2nd/GH7 (0.02271 / 125, 143.2 steps) and cutting s=32 1-LSB box jitter
      from 4.68 px / +-15.8% size down to 0.75 px / +-2.4% size!
2. Pool-safe, coef-budget-compliant architecture (`v3_compact`, ~612K params):
   - Keeps stem_early.0 as Conv(3->12, 3, s=2) so activation pool stays ~595 KB (<= 677 KB).
   - Upgrades stem_early[1:] from 1.9K DWConv to ~19K pool-safe inverted residuals (no 6x blowup at 64x80).
   - Drops mv2.features[13] (118K params) so estimated Acuity coef_blocks drops from 1,131,840 B
     to ~985 KB (strictly UNDER stock max 3rd reference 1,042,560 B!).
   - Adds ResBlock(64) on p3 (stride-8) and keeps 2x DWConv decoupled heads on p3 & n4 (1x on n5).
3. Accuracy recovery vs kd_best (Eye F1=65.5%, Head R=75.0%):
   - Live online logit + feature distillation from `s5m2_yolox320_kd_best.pt` on the exact same
     320x256 [B, 7, 1680] augmented batch (plus 640px teacher soft boxes + frozen mv2[:5] stem KD).
   - Tighter anchor matching (center-dist capped to max_box_dist*gs) + IoU-aware obj target
     + mild Focal weighting + label smoothing (prevents overconfident saturation & dx=+-6 spikes).
   - Random +-8px shift jitter + mild zoom-out (0.55..1.25) for stride-8 8-14px eyes.
   - Fixed-global-range UINT8 QAT STE matching the exact [-C, +C] NBG output contract.
4. Separate outputs ONLY (never modifies v2 files, dataset, or existing .pt weights):
   - Weights: weights/s5m2_yolox320_vip_v3_best.pt
   - Package: weights/vipnano_pkg_v3/ (deploy ONNX [1,1680,7], IMAGE_NV12, reverse_channel=false,
     150-img calib set, inputmeta.yml, run_acuity_compile.sh, inspect_nbg.py, audit report).
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import s5m2_yolox_320_kd as kd_mod  # noqa: E402
import s5m2_yolox_320_vip as vip  # noqa: E402

IMG_W, IMG_H = vip.IMG_W, vip.IMG_H
ACTIVE_W, ACTIVE_H = vip.ACTIVE_W, vip.ACTIVE_H
PAD_Y = vip.PAD_Y
STRIDES = vip.STRIDES
SAFE_POOL_BYTES = vip.SAFE_POOL_BYTES
STOCK_COEF_REF_BYTES = 1_042_560
TOTAL_VPMN_LIMIT_BYTES = 1_441_792
VIPNANO_SAFE_OPS = vip.VIPNANO_SAFE_OPS | {"Clip"}


def compute_fixed_u8_from_clamp(bound: float) -> tuple[float, int]:
    lo, hi = -abs(bound), abs(bound)
    scale = (hi - lo) / 255.0
    zp = int(round(-lo / scale))
    return float(scale), max(0, min(255, zp))


def fake_quant_uint8_fixed_ste(x: torch.Tensor, scale: float, zp: int) -> torch.Tensor:
    xq = (torch.round(x / scale + float(zp)).clamp(0.0, 255.0) - float(zp)) * scale
    return x + (xq - x).detach()


def letterbox_s5m2_shift(
    bgr: np.ndarray,
    shift_x: int = 0,
    shift_y: int = 0,
) -> tuple[np.ndarray, float, float, float]:
    oh, ow = bgr.shape[:2]
    scale = min(ACTIVE_W / ow, ACTIVE_H / oh)
    nw, nh = int(round(ow * scale)), int(round(oh * scale))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    dx = (IMG_W - nw) // 2 + shift_x
    dy = PAD_Y + (ACTIVE_H - nh) // 2 + shift_y

    src_x1 = max(0, -dx)
    src_y1 = max(0, -dy)
    dst_x1 = max(0, dx)
    dst_y1 = max(0, dy)
    copy_w = min(nw - src_x1, IMG_W - dst_x1)
    copy_h = min(nh - src_y1, IMG_H - dst_y1)
    if copy_w > 0 and copy_h > 0:
        canvas[dst_y1:dst_y1 + copy_h, dst_x1:dst_x1 + copy_w] = resized[src_y1:src_y1 + copy_h, src_x1:src_x1 + copy_w]

    canvas = vip.simulate_nv12_bgr(canvas)
    return canvas, scale, float(dx), float(dy)


class FursuitS5M2V3Dataset(Dataset):
    """RAM-cached dataset with mild shift + small-eye zoom-out augs and optional 640px teacher boxes."""

    def __init__(
        self,
        split: str,
        augment: bool = False,
        cache_max_side: int = 640,
        teacher_weights: Path | None = None,
        teacher_conf: float = 0.22,
        neg_oversample: int = 1,
    ) -> None:
        self.img_dir = vip.DATASET_DIR / "images" / split
        self.lbl_dir = vip.DATASET_DIR / "labels" / split
        self.augment = augment
        self.cache: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.indices: list[int] = []
        self.neg_count = 0

        teacher = None
        if teacher_weights is not None and teacher_weights.exists():
            from ultralytics import YOLO

            teacher = YOLO(str(teacher_weights))
            print(f"[KD-640] Caching teacher boxes for '{split}' using {teacher_weights.name}...")

        img_paths = sorted(self.img_dir.glob("*.jpg"))
        for idx, img_p in enumerate(img_paths, start=1):
            lbl_p = self.lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                continue
            bgr = cv2.imdecode(np.fromfile(str(img_p), dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            oh, ow = bgr.shape[:2]
            sc = min(1.0, cache_max_side / max(oh, ow))
            if sc < 1.0:
                bgr = cv2.resize(bgr, (int(round(ow * sc)), int(round(oh * sc))), interpolation=cv2.INTER_AREA)
                oh, ow = bgr.shape[:2]

            gt_boxes = []
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    c = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])
                    gt_boxes.append([c, xc * ow, yc * oh, bw * ow, bh * oh])
            gt_arr = np.array(gt_boxes, dtype=np.float32) if gt_boxes else np.zeros((0, 5), dtype=np.float32)
            is_neg = len(gt_arr) == 0
            if is_neg:
                self.neg_count += 1

            t_boxes = []
            if teacher is not None and not is_neg:
                res = teacher.predict(bgr, conf=teacher_conf, device=0, verbose=False)[0]
                if res.boxes is not None and len(res.boxes) > 0:
                    heads, eyes = [], []
                    for cid, cf, xywh in zip(
                        res.boxes.cls.tolist(),
                        res.boxes.conf.tolist(),
                        res.boxes.xywh.tolist(),
                    ):
                        item = (int(cid), float(xywh[0]), float(xywh[1]), float(xywh[2]), float(xywh[3]), float(cf))
                        (heads if item[0] == 0 else eyes).append(item)
                    for h_item in heads:
                        t_boxes.append(list(h_item))
                    for e_item in eyes:
                        if not heads or any(vip._eye_in_head_xywh(e_item[1:5], h_item[1:5]) for h_item in heads):
                            t_boxes.append(list(e_item))
            t_arr = np.array(t_boxes, dtype=np.float32) if t_boxes else np.zeros((0, 6), dtype=np.float32)

            ci = len(self.cache)
            self.cache.append((bgr, gt_arr, t_arr))
            self.indices.append(ci)
            if is_neg and augment and neg_oversample > 1:
                for _ in range(neg_oversample - 1):
                    self.indices.append(ci)

            if teacher is not None and (idx % 200 == 0 or idx == len(img_paths)):
                print(f"  [KD-640] Teacher cache: {idx}/{len(img_paths)}")

        if not self.cache:
            raise SystemExit(f"No samples found in {self.img_dir}")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bgr_src, gt_src, t_src = self.cache[self.indices[i]]
        bgr = bgr_src.copy()
        gt = gt_src.copy()
        t_boxes = t_src.copy()
        oh, ow = bgr.shape[:2]
        sx, sy = 0, 0

        if self.augment:
            if random.random() < 0.5:
                bgr = cv2.flip(bgr, 1)
                if len(gt):
                    gt[:, 1] = ow - gt[:, 1]
                if len(t_boxes):
                    t_boxes[:, 1] = ow - t_boxes[:, 1]
            # Mild zoom-out bias creates more 8-14px eyes while keeping framing realistic
            if random.random() < 0.70:
                sc = random.uniform(0.58, 1.24)
                nh, nw = max(32, int(oh * sc)), max(32, int(ow * sc))
                bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
                if len(gt):
                    gt[:, 1:5] *= sc
                if len(t_boxes):
                    t_boxes[:, 1:5] *= sc
                oh, ow = nh, nw
            # Random small shift breaks stride-8 grid-phase overfitting on small eyes
            if random.random() < 0.60:
                sx = random.randint(-8, 8)
                sy = random.randint(-6, 6)
            # Mild color/exposure jitter
            if random.random() < 0.65:
                alpha = random.uniform(0.75, 1.25)
                beta = random.uniform(-18, 18)
                bgr = np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            if random.random() < 0.25:
                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.85, 1.15), 0, 255)
                bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        canvas, scale, dx, dy = letterbox_s5m2_shift(bgr, shift_x=sx, shift_y=sy)
        gt = vip.FursuitS5M2KDDataset._transform_boxes(gt, scale, dx, dy)
        t_boxes = vip.FursuitS5M2KDDataset._transform_boxes(t_boxes, scale, dx, dy)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        return torch.from_numpy(rgb), torch.from_numpy(gt), torch.from_numpy(t_boxes)


class IRBlock(nn.Module):
    """Pool-safe inverted residual block using ConvBNAct(ReLU6) + residual Add."""

    def __init__(self, c1: int, c2: int, mid: int, s: int = 1) -> None:
        super().__init__()
        self.use_res = s == 1 and c1 == c2
        self.net = nn.Sequential(
            vip.ConvBNAct(c1, mid, 1, 1),
            vip.ConvBNAct(mid, mid, 3, s, g=mid),
            nn.Conv2d(mid, c2, 1, 1, bias=False),
            nn.BatchNorm2d(c2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)
        return (x + y) if self.use_res else y


class S5M2YoloX320VIPV3(nn.Module):
    """VIPNano-DI v3: pool-safe ~612K params (coef < 1.04 MB) + p3 ResBlock + ONNX-safe Clip output bounds."""

    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        reg_clamp: float = 3.0,
        output_clamp: float = 3.0,
        drop_f13: bool = True,
        keep_n4_2conv: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.reg_clamp = float(reg_clamp)
        self.output_clamp = float(output_clamp)
        self.qat_enabled = False
        self.qat_scale, self.qat_zp = compute_fixed_u8_from_clamp(max(self.reg_clamp, self.output_clamp, 1e-3))

        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        mv2 = mobilenet_v2(weights=weights)

        # Pool-safe upgraded stem (~19.3K params vs v2's 1.9K!):
        # Layer 0 stays 3->12 s=2 (240KB in + 240KB out = 480KB).
        # At 64x80 (5KB/ch), mid=48 -> 240KB max (no 6x pool blowup!).
        self.stem_early = nn.Sequential(
            vip.ConvBNAct(3, 12, 3, 2),
            vip.ConvBNAct(12, 24, 3, 2),
            IRBlock(24, 24, mid=48, s=1),
            IRBlock(24, 32, mid=48, s=2),
            IRBlock(32, 32, mid=128, s=1),
        )
        self.mv2_c3 = nn.Sequential(*mv2.features[5:7])  # 40x32, 32ch (29.7K)
        end_idx = 13 if drop_f13 else 14
        self.stage4 = nn.Sequential(*mv2.features[7:end_idx])  # 20x16, 96ch (368.8K if drop_f13 else 487.0K)
        self.stage5 = nn.Sequential(
            vip.DWConv(96, 128, 3, 2),
            vip.ResBlock(128),
            vip.ConvBNAct(128, 96, 1, 1),
        )

        # Compact 64ch PAN-FPN + small-eye ResBlock(64) on p3 (stride 8)
        self.lat4 = vip.ConvBNAct(96, 64, 1, 1)
        self.lat3 = vip.ConvBNAct(32, 64, 1, 1)
        self.fpn4 = vip.DWConv(96 + 64, 64, 3, 1)
        self.fpn3 = nn.Sequential(vip.DWConv(64 + 64, 64, 3, 1), vip.ResBlock(64))
        self.down3 = vip.DWConv(64, 64, 3, 2)
        self.pan4 = vip.DWConv(64 + 64, 64, 3, 1)
        self.down4 = vip.DWConv(64, 64, 3, 2)
        self.pan5 = vip.DWConv(96 + 64, 64, 3, 1)

        # Capacity allocation: p3=2 DWConv, n4=(2 if keep_n4_2conv else 1) DWConv, n5=1 DWConv
        depths = (2, 2 if keep_n4_2conv else 1, 1)
        self.reg_stems = nn.ModuleList([nn.Sequential(*[vip.DWConv(64, 64, 3, 1) for _ in range(d)]) for d in depths])
        self.cls_stems = nn.ModuleList([nn.Sequential(*[vip.DWConv(64, 64, 3, 1) for _ in range(d)]) for d in depths])
        self.reg_preds = nn.ModuleList([nn.Conv2d(64, 4, 1) for _ in range(3)])
        self.obj_preds = nn.ModuleList([nn.Conv2d(64, 1, 1) for _ in range(3)])
        self.cls_preds = nn.ModuleList([nn.Conv2d(64, num_classes, 1) for _ in range(3)])

        # Mild negative prior bias inside [-C, +C] (p=0.05 -> logit=-2.944 if C=3.0)
        prior_bias = -2.2 if self.output_clamp <= 3.5 else -3.0
        for m in self.obj_preds:
            nn.init.constant_(m.bias, prior_bias)
        for m in self.cls_preds:
            nn.init.constant_(m.bias, -1.8)

    def freeze_pretrained_stages(self, freeze: bool) -> None:
        for mod in (self.mv2_c3, self.stage4):
            for p in mod.parameters():
                p.requires_grad = not freeze

    def _clamp_output(self, reg: torch.Tensor, obj: torch.Tensor, cls: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.reg_clamp > 0.0:
            reg = torch.cat(
                [
                    reg[:, 0:2].clamp(-self.reg_clamp, self.reg_clamp),
                    reg[:, 2:4].clamp(-2.0, self.reg_clamp),
                ],
                dim=1,
            )
        if self.output_clamp > 0.0:
            obj = obj.clamp(-self.output_clamp, self.output_clamp)
            cls = cls.clamp(-self.output_clamp, self.output_clamp)
        return reg, obj, cls

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        stem_feat = self.stem_early(x)
        c3 = self.mv2_c3(stem_feat)
        c4 = self.stage4(c3)
        c5 = self.stage5(c4)

        p4 = self.fpn4(torch.cat([F.interpolate(c5, size=c4.shape[2:], mode="nearest"), self.lat4(c4)], dim=1))
        p3 = self.fpn3(torch.cat([F.interpolate(p4, size=c3.shape[2:], mode="nearest"), self.lat3(c3)], dim=1))
        n4 = self.pan4(torch.cat([self.down3(p3), p4], dim=1))
        n5 = self.pan5(torch.cat([self.down4(n4), c5], dim=1))

        outs_raw = []
        outs_c = []
        for i, feat in enumerate((p3, n4, n5)):
            rf = self.reg_stems[i](feat)
            cf = self.cls_stems[i](feat)
            reg = self.reg_preds[i](rf)
            obj = self.obj_preds[i](rf)
            cls = self.cls_preds[i](cf)
            if return_aux:
                outs_raw.append(torch.cat([reg, obj, cls], dim=1).flatten(2))
            reg_c, obj_c, cls_c = self._clamp_output(reg, obj, cls)
            outs_c.append(torch.cat([reg_c, obj_c, cls_c], dim=1).flatten(2))

        y = torch.cat(outs_c, dim=2)  # [B, 7, 1680]
        if self.qat_enabled and self.training:
            y = fake_quant_uint8_fixed_ste(y, self.qat_scale, self.qat_zp)
        if return_aux:
            return y, torch.cat(outs_raw, dim=2), stem_feat
        return y


class S5M2YoloX320VIPV3Deploy(nn.Module):
    """Deploy wrapper folding first ConvBN + /255.0 and emitting [1, 1680, 7] (NBG [7, 1680, 1])."""

    def __init__(self, base: S5M2YoloX320VIPV3) -> None:
        super().__init__()
        self.reg_clamp = base.reg_clamp
        self.output_clamp = base.output_clamp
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
        first_block: vip.ConvBNAct = self.stem_early[0]
        conv, bn = first_block.conv, first_block.bn
        w = conv.weight.detach().clone()
        b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(w.shape[0], device=w.device)
        inv_std = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
        w_fused = (w * inv_std.view(-1, 1, 1, 1)) / 255.0
        b_fused = (b - bn.running_mean.detach()) * inv_std + bn.bias.detach()
        new_conv = nn.Conv2d(
            conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
            conv.dilation, conv.groups, bias=True,
        ).to(w.device)
        new_conv.weight.copy_(w_fused)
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
            if self.reg_clamp > 0.0:
                reg = torch.cat(
                    [
                        reg[:, 0:2].clamp(-self.reg_clamp, self.reg_clamp),
                        reg[:, 2:4].clamp(-2.0, self.reg_clamp),
                    ],
                    dim=1,
                )
            if self.output_clamp > 0.0:
                obj = obj.clamp(-self.output_clamp, self.output_clamp)
                cls = cls.clamp(-self.output_clamp, self.output_clamp)
            outs.append(torch.cat([reg, obj, cls], dim=1).flatten(2))
        y = torch.cat(outs, dim=2)  # [B, 7, 1680]
        return y.permute(0, 2, 1)   # [B, 1680, 7] -> NBG dims=[7, 1680, 1]


def match_anchors_v3(
    xc: float,
    yc: float,
    w: float,
    h: float,
    grid_cx: torch.Tensor,
    grid_cy: torch.Tensor,
    gs: torch.Tensor,
    max_box_dist: float = 2.0,
) -> torch.Tensor:
    """Center-distance-capped assignment to prevent wild dx/dy=+-6 on large heads."""
    x1, y1, x2, y2 = xc - w * 0.5, yc - h * 0.5, xc + w * 0.5, yc + h * 0.5
    max_side = max(w, h)
    if max_side < 28:
        scale_ok = gs == 8.0
    elif max_side < 72:
        scale_ok = (gs == 8.0) | (gs == 16.0)
    elif max_side < 140:
        scale_ok = (gs == 16.0) | (gs == 32.0)
    else:
        scale_ok = gs == 32.0

    dist_x = torch.abs(grid_cx - xc)
    dist_y = torch.abs(grid_cy - yc)
    radius = (1.5 if max_side < 28 else min(1.5, max_box_dist)) * gs
    in_center = (dist_x <= radius) & (dist_y <= radius)
    in_box_cap = (grid_cx >= x1) & (grid_cx <= x2) & (grid_cy >= y1) & (grid_cy <= y2) & (dist_x <= max_box_dist * gs) & (dist_y <= max_box_dist * gs)
    pos_mask = scale_ok & (in_center | in_box_cap)
    if not pos_mask.any():
        dist = dist_x ** 2 + dist_y ** 2
        dist = torch.where(scale_ok, dist, torch.full_like(dist, 1e12))
        return torch.argmin(dist).unsqueeze(0)
    return torch.nonzero(pos_mask, as_tuple=False).squeeze(1)


def compute_loss_v3(
    raw_clamped: torch.Tensor,
    raw_unclamped: torch.Tensor,
    gt_targets: list[torch.Tensor],
    teacher_targets: list[torch.Tensor],
    gx: torch.Tensor,
    gy: torch.Tensor,
    gs: torch.Tensor,
    eye_weight: float = 2.2,
    small_eye_boost: float = 1.35,
    kd640_weight: float = 0.35,
    focal_gamma: float = 1.5,
    iou_obj: bool = True,
    label_smooth: float = 0.02,
    max_box_dist: float = 2.0,
    reg_clamp: float = 3.0,
    output_clamp: float = 3.0,
    range_pen_weight: float = 0.08,
) -> torch.Tensor:
    """Fully vectorized loss (avoids 100+ CUDA IndexBackward ops -> ~25x faster backward!)."""
    device = raw_clamped.device
    B = raw_clamped.shape[0]
    p = raw_clamped.permute(0, 2, 1)  # [B, 1680, 7]

    cx_p = (p[..., 0] + gx) * gs
    cy_p = (p[..., 1] + gy) * gs
    bw_p = torch.exp(p[..., 2].clamp(-2.0, max(2.0, reg_clamp if reg_clamp > 0 else 4.0))) * gs
    bh_p = torch.exp(p[..., 3].clamp(-2.0, max(2.0, reg_clamp if reg_clamp > 0 else 4.0))) * gs
    pred_xyxy = torch.stack([cx_p - bw_p * 0.5, cy_p - bh_p * 0.5, cx_p + bw_p * 0.5, cy_p + bh_p * 0.5], dim=-1)

    grid_cx_np = ((gx + 0.5) * gs).detach().cpu().numpy()
    grid_cy_np = ((gy + 0.5) * gs).detach().cpu().numpy()
    gs_np = gs.detach().cpu().numpy()

    b_list: list[np.ndarray] = []
    a_list: list[np.ndarray] = []
    box_list: list[np.ndarray] = []
    cls_list: list[np.ndarray] = []
    cw_list: list[np.ndarray] = []
    soft_obj_list: list[np.ndarray] = []
    is_kd_list: list[np.ndarray] = []

    def _match_np(xc: float, yc: float, w: float, h: float) -> np.ndarray:
        x1, y1, x2, y2 = xc - w * 0.5, yc - h * 0.5, xc + w * 0.5, yc + h * 0.5
        ms = max(w, h)
        if ms < 28:
            sok = gs_np == 8.0
        elif ms < 72:
            sok = (gs_np == 8.0) | (gs_np == 16.0)
        elif ms < 140:
            sok = (gs_np == 16.0) | (gs_np == 32.0)
        else:
            sok = gs_np == 32.0
        dx = np.abs(grid_cx_np - xc)
        dy = np.abs(grid_cy_np - yc)
        rad = (1.5 if ms < 28 else min(1.5, max_box_dist)) * gs_np
        in_c = (dx <= rad) & (dy <= rad)
        in_b = (grid_cx_np >= x1) & (grid_cx_np <= x2) & (grid_cy_np >= y1) & (grid_cy_np <= y2) & (dx <= max_box_dist * gs_np) & (dy <= max_box_dist * gs_np)
        idx = np.nonzero(sok & (in_c | in_b))[0]
        if len(idx) == 0:
            d2 = np.where(sok, dx * dx + dy * dy, 1e12)
            idx = np.array([int(np.argmin(d2))], dtype=np.int64)
        return idx

    obj_t_np = np.zeros((B, 1680), dtype=np.float32)
    obj_w_np = np.ones((B, 1680), dtype=np.float32)
    num_pos = 0.0

    for b in range(B):
        gt_np = gt_targets[b].numpy() if gt_targets[b].numel() else np.zeros((0, 5), dtype=np.float32)
        for g in gt_np:
            cid = int(g[0])
            xc, yc, w, h = float(g[1]), float(g[2]), float(g[3]), float(g[4])
            idx = _match_np(xc, yc, w, h)
            n = len(idx)
            cw = eye_weight if cid == 1 else 1.0
            if cid == 1 and max(w, h) < 16.0:
                cw *= small_eye_boost
            b_list.append(np.full(n, b, dtype=np.int64))
            a_list.append(idx)
            box_list.append(np.tile(np.array([xc - w * 0.5, yc - h * 0.5, xc + w * 0.5, yc + h * 0.5], dtype=np.float32), (n, 1)))
            ct = np.full((n, 2), label_smooth, dtype=np.float32)
            ct[:, cid] = 1.0 - label_smooth
            cls_list.append(ct)
            cw_list.append(np.full(n, cw, dtype=np.float32))
            soft_obj_list.append(np.ones(n, dtype=np.float32))
            is_kd_list.append(np.zeros(n, dtype=bool))
            obj_w_np[b, idx] = np.maximum(obj_w_np[b, idx], cw)
            if not iou_obj:
                obj_t_np[b, idx] = 1.0
            num_pos += n * cw

        if kd640_weight > 0.0 and teacher_targets[b].numel():
            tb_np = teacher_targets[b].numpy()
            for t in tb_np:
                cid = int(t[0])
                xc, yc, w, h, t_conf = float(t[1]), float(t[2]), float(t[3]), float(t[4]), float(t[5])
                idx = _match_np(xc, yc, w, h)
                n = len(idx)
                cw = (eye_weight if cid == 1 else 1.0) * kd640_weight * t_conf
                soft_obj = min(0.92, max(0.35, t_conf))
                b_list.append(np.full(n, b, dtype=np.int64))
                a_list.append(idx)
                box_list.append(np.tile(np.array([xc - w * 0.5, yc - h * 0.5, xc + w * 0.5, yc + h * 0.5], dtype=np.float32), (n, 1)))
                ct = np.full((n, 2), label_smooth, dtype=np.float32)
                ct[:, cid] = soft_obj
                cls_list.append(ct)
                cw_list.append(np.full(n, cw, dtype=np.float32))
                soft_obj_list.append(np.full(n, soft_obj, dtype=np.float32))
                is_kd_list.append(np.ones(n, dtype=bool))
                obj_t_np[b, idx] = np.maximum(obj_t_np[b, idx], soft_obj)
                num_pos += n * cw * 0.5

    denom = max(1.0, num_pos)
    if b_list:
        bi = torch.from_numpy(np.concatenate(b_list)).to(device)
        ai = torch.from_numpy(np.concatenate(a_list)).to(device)
        tbox = torch.from_numpy(np.concatenate(box_list)).to(device)
        tcls = torch.from_numpy(np.concatenate(cls_list)).to(device)
        tcw = torch.from_numpy(np.concatenate(cw_list)).to(device)
        is_kd_np = np.concatenate(is_kd_list)

        pbox = pred_xyxy[bi, ai]          # SINGLE gather on GPU!
        pcls = p[bi, ai, 5:7]             # SINGLE gather on GPU!
        cious = vip.box_ciou_pair(pbox, tbox)
        loss_iou = ((1.0 - cious) * tcw).sum() / denom
        loss_cls = (F.binary_cross_entropy_with_logits(pcls, tcls, reduction="none").sum(dim=1) * tcw).sum() / denom

        if iou_obj:
            gt_mask = ~is_kd_np
            if gt_mask.any():
                c_np = cious.detach().cpu().numpy()[gt_mask].clip(0.25, 0.98)
                bn = np.concatenate(b_list)[gt_mask]
                an = np.concatenate(a_list)[gt_mask]
                np.maximum.at(obj_t_np, (bn, an), c_np)
    else:
        loss_iou = torch.tensor(0.0, device=device)
        loss_cls = torch.tensor(0.0, device=device)

    obj_t = torch.from_numpy(obj_t_np).to(device)
    obj_w = torch.from_numpy(obj_w_np).to(device)
    obj_logits = p[..., 4]
    raw_obj_bce = F.binary_cross_entropy_with_logits(obj_logits, obj_t, reduction="none")
    if focal_gamma > 0.0:
        obj_prob = torch.sigmoid(obj_logits)
        pt_err = torch.abs(obj_t - obj_prob)
        neg_mask = obj_t < 0.05
        focal_w = torch.where(neg_mask, pt_err.pow(focal_gamma), torch.ones_like(pt_err))
        loss_obj = (raw_obj_bce * obj_w * focal_w).sum() / denom
    else:
        loss_obj = (raw_obj_bce * obj_w).sum() / denom

    loss_pen = torch.tensor(0.0, device=device)
    if range_pen_weight > 0.0:
        parts = []
        if reg_clamp > 0.0:
            margin_r = max(0.5, reg_clamp - 0.15)
            parts.append(F.relu(raw_unclamped[:, 0:2, :].abs() - margin_r).pow(2).mean())
            parts.append(F.relu(raw_unclamped[:, 2:4, :] - margin_r).pow(2).mean())
            parts.append(F.relu(-raw_unclamped[:, 2:4, :] - 1.85).pow(2).mean())
        if output_clamp > 0.0:
            margin_o = max(0.5, output_clamp - 0.15)
            parts.append(F.relu(raw_unclamped[:, 4:7, :].abs() - margin_o).pow(2).mean())
        if parts:
            loss_pen = range_pen_weight * sum(parts)

    return 5.0 * loss_iou + 1.2 * loss_obj + loss_cls + loss_pen


def compute_kd_best_logit_loss(
    student_raw: torch.Tensor,
    teacher_raw: torch.Tensor,
) -> torch.Tensor:
    """Online probability-space KD from s5m2_yolox320_kd_best.pt on exact same [B, 7, 1680] grid."""
    t_prob_obj = torch.sigmoid(teacher_raw[:, 4:5, :]).detach()
    t_prob_cls = torch.sigmoid(teacher_raw[:, 5:7, :]).detach()
    s_obj = student_raw[:, 4:5, :]
    s_cls = student_raw[:, 5:7, :]

    # Focus objectness KD where teacher is active OR moderately uncertain (also suppresses hard negs!)
    obj_loss = F.binary_cross_entropy_with_logits(s_obj, t_prob_obj.clamp(0.04, 0.96), reduction="mean") * 4.0
    pos_w = (t_prob_obj >= 0.18).float()
    cls_loss = (
        (F.binary_cross_entropy_with_logits(s_cls, t_prob_cls.clamp(0.04, 0.96), reduction="none") * pos_w).sum()
        / pos_w.sum().clamp(min=1.0)
    )
    # Soft reg KD only where teacher is confident (prevents copying teacher's unbounded dx=+-6!)
    t_reg_ok = (t_prob_obj >= 0.45).float() * (teacher_raw[:, 0:2, :].abs() <= 2.8).all(dim=1, keepdim=True).float()
    reg_loss = (
        (F.smooth_l1_loss(student_raw[:, 0:4, :], teacher_raw[:, 0:4, :].clamp(-2.9, 2.9).detach(), reduction="none") * t_reg_ok).sum()
        / t_reg_ok.sum().clamp(min=1.0)
    )
    return obj_loss + cls_loss + 0.5 * reg_loss


@torch.no_grad()
def evaluate_v3(
    model: nn.Module,
    loader: DataLoader,
    gx: torch.Tensor,
    gy: torch.Tensor,
    gs: torch.Tensor,
    device: torch.device,
    mode: str = "fp32",
    fixed_scale: float | None = None,
    fixed_zp: int | None = None,
    conf_thr: float = 0.25,
) -> dict:
    model.eval()
    stats = {0: {"tp": 0, "fp": 0, "gt": 0}, 1: {"tp": 0, "fp": 0, "gt": 0}}
    eye_buckets = {">=14px": {"hit": 0, "gt": 0}, "8-14px": {"hit": 0, "gt": 0}, "<8px": {"hit": 0, "gt": 0}}
    neg = {"total": 0, "clean": 0, "fp_boxes": 0}

    for imgs, targets, _ in loader:
        raw = model(imgs.to(device))
        if mode == "dyn_u8":
            xmin = raw.amin(dim=(1, 2), keepdim=True)
            xmax = raw.amax(dim=(1, 2), keepdim=True)
            sc = (xmax - xmin).clamp(min=1e-5) / 255.0
            raw = torch.round((raw - xmin) / sc).clamp(0.0, 255.0) * sc + xmin
        elif mode == "fixed_u8":
            assert fixed_scale is not None and fixed_zp is not None
            raw = (torch.round(raw / fixed_scale + float(fixed_zp)).clamp(0.0, 255.0) - float(fixed_zp)) * fixed_scale

        p = raw.permute(0, 2, 1)
        cx = (p[..., 0] + gx) * gs
        cy = (p[..., 1] + gy) * gs
        bw = torch.exp(p[..., 2].clamp(-4.0, 4.0)) * gs
        bh = torch.exp(p[..., 3].clamp(-4.0, 4.0)) * gs
        boxes_np = torch.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], dim=-1).cpu().numpy()
        scores_np = (torch.sigmoid(p[..., 4:5]) * torch.sigmoid(p[..., 5:7])).cpu().numpy()

        for b in range(len(targets)):
            gt = targets[b].numpy()
            is_neg = len(gt) == 0
            img_fp = 0
            for cls_id in (0, 1):
                gt_c = gt[gt[:, 0] == cls_id] if len(gt) else np.zeros((0, 5))
                gt_xyxy = (
                    np.stack([gt_c[:, 1] - gt_c[:, 3] * 0.5, gt_c[:, 2] - gt_c[:, 4] * 0.5, gt_c[:, 1] + gt_c[:, 3] * 0.5, gt_c[:, 2] + gt_c[:, 4] * 0.5], axis=-1)
                    if len(gt_c)
                    else np.zeros((0, 4))
                )
                stats[cls_id]["gt"] += len(gt_xyxy)
                sc_b = scores_np[b, :, cls_id]
                m = sc_b >= conf_thr
                pb, ps = boxes_np[b, m], sc_b[m]
                keep = vip.nms_numpy(pb, ps, 0.45)
                pb, ps = pb[keep], ps[keep]
                if is_neg:
                    img_fp += len(pb)
                matched = set()
                thr = 0.35 if cls_id == 1 else 0.50
                for box in pb:
                    biou, bj = 0.0, -1
                    for j, gbox in enumerate(gt_xyxy):
                        if j in matched:
                            continue
                        xx1, yy1 = max(box[0], gbox[0]), max(box[1], gbox[1])
                        xx2, yy2 = min(box[2], gbox[2]), min(box[3], gbox[3])
                        inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
                        a1 = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
                        a2 = max(0.0, gbox[2] - gbox[0]) * max(0.0, gbox[3] - gbox[1])
                        iou = inter / (a1 + a2 - inter + 1e-6)
                        if iou > biou:
                            biou, bj = iou, j
                    if biou >= thr and bj >= 0:
                        matched.add(bj)
                        stats[cls_id]["tp"] += 1
                    else:
                        stats[cls_id]["fp"] += 1
                if cls_id == 1:
                    for j, g in enumerate(gt_c):
                        sz = max(float(g[3]), float(g[4]))
                        key = ">=14px" if sz >= 14.0 else ("8-14px" if sz >= 8.0 else "<8px")
                        eye_buckets[key]["gt"] += 1
                        if j in matched:
                            eye_buckets[key]["hit"] += 1
            if is_neg:
                neg["total"] += 1
                neg["fp_boxes"] += img_fp
                if img_fp == 0:
                    neg["clean"] += 1

    out = {"buckets": eye_buckets, "neg": neg}
    for cls_id, name in ((0, "head"), (1, "eye")):
        tp, fp, gt_n = stats[cls_id]["tp"], stats[cls_id]["fp"], stats[cls_id]["gt"]
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, gt_n)
        f1 = 2 * prec * rec / max(1e-6, prec + rec)
        out[name] = {"P": prec, "R": rec, "F1": f1, "tp": tp, "fp": fp, "gt": gt_n}
    return out


def export_calibration_set_v3(out_dir: Path, count: int = 150, seed: int = 42) -> dict:
    calib_dir = out_dir / "calib_imgs"
    calib_dir.mkdir(parents=True, exist_ok=True)
    for old in calib_dir.glob("*.jpg"):
        old.unlink()

    img_dir = vip.DATASET_DIR / "images" / "train"
    lbl_dir = vip.DATASET_DIR / "labels" / "train"
    pos_imgs, neg_imgs = [], []
    for p in sorted(img_dir.glob("*.jpg")):
        lp = lbl_dir / f"{p.stem}.txt"
        if not lp.exists():
            continue
        (neg_imgs if lp.stat().st_size == 0 else pos_imgs).append(p)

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
        canvas, _, _, _ = vip.letterbox_s5m2(bgr)
        dst = calib_dir / f"calib_{idx:03d}.jpg"
        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if ok:
            dst.write_bytes(buf.tobytes())
            lines.append(f"calib_imgs/{dst.name}")

    (out_dir / "dataset.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    inputmeta = """# Vivante Acuity / Pegasus inputmeta template for S5M2 VIPNano-DI v3 (hw_target=0x84)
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


def build_vipnano_package_v3(
    weights_path: Path,
    out_dir: Path,
    reg_clamp: float,
    output_clamp: float,
    drop_f13: bool,
    keep_n4_2conv: bool,
    calib_count: int = 150,
) -> dict:
    import onnx

    out_dir.mkdir(parents=True, exist_ok=True)
    base = S5M2YoloX320VIPV3(
        num_classes=2, pretrained=False,
        reg_clamp=reg_clamp, output_clamp=output_clamp,
        drop_f13=drop_f13, keep_n4_2conv=keep_n4_2conv,
    ).eval()
    base.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    deploy = S5M2YoloX320VIPV3Deploy(base).eval()

    test_in = torch.rand(1, 3, IMG_H, IMG_W)
    with torch.no_grad():
        y_base = base(test_in).permute(0, 2, 1)
        y_dep = deploy(test_in * 255.0)
    max_diff = float((y_base - y_dep).abs().max().item())
    n_params = sum(p.numel() for p in deploy.parameters())
    pool_info = vip.audit_activation_pool(deploy, test_in * 255.0)

    onnx_path = out_dir / "s5m2_yolox320_vip_v3_deploy.onnx"
    torch.onnx.export(
        deploy, test_in * 255.0, str(onnx_path),
        input_names=["input"], output_names=["output_1680x7"],
        opset_version=13, dynamo=False, do_constant_folding=True,
    )
    m_onnx = onnx.load(str(onnx_path))
    onnx.checker.check_model(m_onnx)
    ops = sorted({n.op_type for n in m_onnx.graph.node})
    unsupported = [op for op in ops if op not in VIPNANO_SAFE_OPS]
    in_shape = [d.dim_value for d in m_onnx.graph.input[0].type.tensor_type.shape.dim]
    out_shape = [d.dim_value for d in m_onnx.graph.output[0].type.tensor_type.shape.dim]

    calib_info = export_calibration_set_v3(out_dir, count=calib_count)

    # Copy compile script (patched for v3 NAME/ONNX_FILE) and inspect_nbg.py from v2 pkg (read-only source!)
    v2_pkg = ROOT / "weights" / "vipnano_pkg"
    src_sh = (v2_pkg / "run_acuity_compile.sh").read_text(encoding="utf-8")
    v3_sh = src_sh.replace('NAME="s5m2_yolox320_vip"', 'NAME="s5m2_yolox320_vip_v3"')
    v3_sh = v3_sh.replace("s5m2_yolox320_vip_deploy.onnx", "s5m2_yolox320_vip_v3_deploy.onnx")
    v3_sh = v3_sh.replace("--iterations 120", f"--iterations {calib_info['total']}")
    v3_sh = v3_sh.replace("120 iters", f"{calib_info['total']} iters")
    sh_path = out_dir / "run_acuity_compile.sh"
    sh_path.write_bytes(v3_sh.replace("\r\n", "\n").encode("utf-8"))
    shutil.copy2(v2_pkg / "inspect_nbg.py", out_dir / "inspect_nbg.py")

    est_coef = int(round(n_params * 1.61))
    est_vpmn = est_coef + 144_000
    exp_sc, exp_zp = compute_fixed_u8_from_clamp(max(reg_clamp, output_clamp))
    lines = [
        "# S5M2 VIPNano-DI v3 Deployment Package Audit Report",
        "",
        f"- **Source weights**: `{weights_path.name}`",
        f"- **Deploy ONNX**: `{onnx_path.name}` (`input={in_shape}` -> `output={out_shape}`, NBG expects `[7, 1680, 1]`)",
        f"- **Fold max abs diff**: `{max_diff:.2e}`",
        f"- **Output clamp**: `dx/dy ∈ [{-reg_clamp:.1f}, +{reg_clamp:.1f}]`, `log(w/h/s) ∈ [-2.0, +{reg_clamp:.1f}]`, `obj/cls ∈ [{-output_clamp:.1f}, +{output_clamp:.1f}]`",
        f"- **Expected NBG quant**: `scale ≈ {exp_sc:.6f}`, `zp ≈ {exp_zp}`",
        f"- **Params (post-fold)**: `{n_params:,}` (est. coef @1.61B = `{est_coef:,} B` vs stock max `1,042,560 B`; est. VPMN = `{est_vpmn:,} B` vs limit `1,441,792 B`)",
        f"- **Est. peak activation pool**: `{pool_info['est_peak_pool_bytes']:,} B` ({pool_info['est_peak_pool_bytes']/1024:.1f} KB) vs `677,376 B` (`fits={pool_info['fits_safe_pool']}`)",
        f"- **ONNX ops ({len(ops)})**: `{', '.join(ops)}`",
        f"- **Unsupported ops**: `{', '.join(unsupported) if unsupported else 'NONE'}`",
        f"- **Calibration set**: `{calib_info['total']}` NV12-simulated images (`pos={calib_info['pos']}`, `neg={calib_info['neg']}`)",
        "",
        "## Top-10 Peak Pool Layers",
        "",
        "| Layer | Shape | In+Out (KB) |",
        "| :--- | :--- | ---: |",
    ]
    for name, shp, in_b, out_b in pool_info["top_layers"][:10]:
        lines.append(f"| `{name}` | `{list(shp)}` | `{(in_b + out_b)/1024:.1f}` |")
    (out_dir / "VIPNANO_AUDIT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[:12]))
    return {"params": n_params, "est_coef": est_coef, "est_pool": pool_info["est_peak_pool_bytes"], "max_diff": max_diff, "ops": ops}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--freeze-epochs", type=int, default=12)
    parser.add_argument("--eye-weight", type=float, default=2.2)
    parser.add_argument("--small-eye-boost", type=float, default=1.35)
    parser.add_argument("--kd-weight", type=float, default=0.30, help="640px teacher box KD weight")
    parser.add_argument("--kd-best-weight", type=float, default=0.35, help="Online kd_best logit KD weight")
    parser.add_argument("--stem-kd-weight", type=float, default=0.60, help="Frozen mv2[:5] stem mimic loss weight")
    parser.add_argument("--reg-clamp", type=float, default=3.0)
    parser.add_argument("--output-clamp", type=float, default=3.0)
    parser.add_argument("--max-box-dist", type=float, default=2.0)
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--label-smooth", type=float, default=0.02)
    parser.add_argument("--no-iou-obj", action="store_true")
    parser.add_argument("--keep-f13", action="store_true", help="Keep mv2.features[13] (+118K params)")
    parser.add_argument("--slim-n4", action="store_true", help="Use 1 DWConv on n4 head (-19.7K params)")
    parser.add_argument("--qat-start-frac", type=float, default=0.72)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calib-count", type=int, default=150)
    parser.add_argument("--save-path", default=str(ROOT / "weights" / "s5m2_yolox320_vip_v3_best.pt"))
    parser.add_argument("--pkg-dir", default=str(ROOT / "weights" / "vipnano_pkg_v3"))
    parser.add_argument("--package-only", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    save_path = Path(args.save_path)
    pkg_dir = Path(args.pkg_dir)
    assert save_path.name != "s5m2_yolox320_vip_v2_best.pt", "Refusing to overwrite v2 weights!"
    assert pkg_dir.resolve() != (ROOT / "weights" / "vipnano_pkg").resolve(), "Refusing to overwrite v2 vipnano_pkg!"

    if args.package_only:
        build_vipnano_package_v3(
            save_path, pkg_dir, args.reg_clamp, args.output_clamp,
            drop_f13=not args.keep_f13, keep_n4_2conv=not args.slim_n4, calib_count=args.calib_count,
        )
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher640 = ROOT / "weights" / "fursuit_best.pt"
    if not teacher640.exists() or args.kd_weight <= 0.0:
        teacher640 = None

    train_ds = FursuitS5M2V3Dataset("train", augment=True, teacher_weights=teacher640, neg_oversample=1)
    val_ds = FursuitS5M2V3Dataset("val", augment=False, teacher_weights=None)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=vip.collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, collate_fn=vip.collate_fn, num_workers=0)

    model = S5M2YoloX320VIPV3(
        num_classes=2, pretrained=True,
        reg_clamp=args.reg_clamp, output_clamp=args.output_clamp,
        drop_f13=not args.keep_f13, keep_n4_2conv=not args.slim_n4,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    q_sc, q_zp = compute_fixed_u8_from_clamp(max(args.reg_clamp, args.output_clamp, 1e-3))
    print(
        f"S5M2YoloX320VIPV3 ready on {device} | params={n_params:,} (est coef={int(n_params*1.61):,} B vs 1,042,560 B) | "
        f"clamp reg=+-{args.reg_clamp} obj/cls=+-{args.output_clamp} -> fixed_u8=({q_sc:.5f}, {q_zp})"
    )
    print(
        f"Dataset: train={len(train_ds)} (neg={train_ds.neg_count}), val={len(val_ds)} (neg={val_ds.neg_count}) | "
        f"ep={args.epochs}, freeze={args.freeze_epochs}, eye_w={args.eye_weight}, kd640={args.kd_weight}, kd_best={args.kd_best_weight}, stem_kd={args.stem_kd_weight}"
    )

    # Online teachers (training only, zero deploy cost)
    imnet_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    imnet_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    teacher_stem = None
    if args.stem_kd_weight > 0.0:
        _mv2 = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        teacher_stem = nn.Sequential(*_mv2.features[:5]).to(device).eval()
        for p in teacher_stem.parameters():
            p.requires_grad = False
        del _mv2

    teacher_kd = None
    kd_wpath = ROOT / "weights" / "s5m2_yolox320_kd_best.pt"
    if args.kd_best_weight > 0.0 and kd_wpath.exists():
        teacher_kd = kd_mod.S5M2YoloX320KD(num_classes=2, pretrained=False).to(device).eval()
        teacher_kd.load_state_dict(torch.load(kd_wpath, map_location=device, weights_only=True))
        for p in teacher_kd.parameters():
            p.requires_grad = False
        print(f"[KD-best] Loaded online teacher {kd_wpath.name} (Eye F1=65.5%, Head R=75.0%)")

    gx, gy, gs = vip.make_grid(device)
    backbone_params = list(model.mv2_c3.parameters()) + list(model.stage4.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    opt = torch.optim.AdamW(
        [{"params": backbone_params, "lr": args.lr * 0.25}, {"params": head_params, "lr": args.lr}],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=4e-5)
    ema = vip.ModelEMA(model, decay=0.992)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    best_ep = 0
    qat_epoch = max(1, int(args.epochs * args.qat_start_frac))
    t0 = time.monotonic()

    if args.freeze_epochs > 0:
        model.freeze_pretrained_stages(True)

    for ep in range(1, args.epochs + 1):
        if ep == args.freeze_epochs + 1:
            model.freeze_pretrained_stages(False)
            print(f"[epoch {ep}] Unfroze pretrained mv2_c3 & stage4 (lr={args.lr * 0.25:.1e})")
        if ep == qat_epoch:
            model.qat_enabled = True
            print(f"[epoch {ep}] Enabled FIXED-GLOBAL UINT8 QAT (scale={q_sc:.5f}, zp={q_zp})")

        model.train()
        total_loss = 0.0
        for imgs, gts, ts in train_loader:
            imgs = imgs.to(device)
            raw_c, raw_u, s_stem = model(imgs, return_aux=True)

            loss = compute_loss_v3(
                raw_c, raw_u, gts, ts, gx, gy, gs,
                eye_weight=args.eye_weight,
                small_eye_boost=args.small_eye_boost,
                kd640_weight=0.0 if teacher640 is None else args.kd_weight,
                focal_gamma=args.focal_gamma,
                iou_obj=not args.no_iou_obj,
                label_smooth=args.label_smooth,
                max_box_dist=args.max_box_dist,
                reg_clamp=args.reg_clamp,
                output_clamp=args.output_clamp,
            )
            if teacher_stem is not None:
                with torch.no_grad():
                    t_stem = teacher_stem((imgs - imnet_mean) / imnet_std)
                loss = loss + args.stem_kd_weight * F.smooth_l1_loss(s_stem, t_stem)
            if teacher_kd is not None:
                with torch.no_grad():
                    t_out = teacher_kd(imgs)  # kd_mod normalizes inside forward()
                loss = loss + args.kd_best_weight * compute_kd_best_logit_loss(raw_c, t_out)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            ema.update(model)
            total_loss += float(loss.item())
        sched.step()

        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            eval_m = ema.ema if ep >= 20 else model
            res_u8 = evaluate_v3(eval_m, val_loader, gx, gy, gs, device, mode="fixed_u8", fixed_scale=q_sc, fixed_zp=q_zp)
            neg_rate = res_u8["neg"]["clean"] / max(1, res_u8["neg"]["total"])
            score = 0.60 * res_u8["eye"]["F1"] + 0.30 * res_u8["head"]["F1"] + 0.10 * neg_rate
            mark = ""
            if ep >= 20 and score > best_score:
                best_score = score
                best_ep = ep
                torch.save(eval_m.state_dict(), save_path)
                mark = " *BEST*"
            eb = res_u8["buckets"]
            tag = "QAT" if ep >= qat_epoch else "FP32"
            print(
                f"Ep {ep:3d}/{args.epochs} [{tag}] {time.monotonic()-t0:5.0f}s | loss={total_loss/len(train_loader):.3f} | "
                f"H {res_u8['head']['P']*100:4.1f}/{res_u8['head']['R']*100:4.1f}/{res_u8['head']['F1']*100:4.1f} | "
                f"E {res_u8['eye']['P']*100:4.1f}/{res_u8['eye']['R']*100:4.1f}/{res_u8['eye']['F1']*100:4.1f} | "
                f"Neg {res_u8['neg']['clean']}/{res_u8['neg']['total']}({res_u8['neg']['fp_boxes']}) | "
                f"8-14:{eb['8-14px']['hit']}/{eb['8-14px']['gt']}{mark}",
                flush=True,
            )

    print(f"\nTraining complete in {time.monotonic() - t0:.1f}s (best_ep={best_ep}, best_score={best_score:.4f}).")
    model.qat_enabled = False
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))

    print("\n============= S5M2 VIPNano-DI v3 Final Offline Eval (val=135, conf>=0.25) =============")
    for lbl, mode in [("FP32", "fp32"), ("Dyn-u8", "dyn_u8"), (f"Fix-u8({q_sc:.5f}/{q_zp})", "fixed_u8")]:
        r = evaluate_v3(model, val_loader, gx, gy, gs, device, mode=mode, fixed_scale=q_sc, fixed_zp=q_zp)
        eb = r["buckets"]
        print(
            f"{lbl:22s} | Head {r['head']['P']*100:5.1f}/{r['head']['R']*100:5.1f}/{r['head']['F1']*100:5.1f} | "
            f"Eye {r['eye']['P']*100:5.1f}/{r['eye']['R']*100:5.1f}/{r['eye']['F1']*100:5.1f} | "
            f"Neg {r['neg']['clean']}/{r['neg']['total']} ({r['neg']['fp_boxes']} FP) | "
            f">=14:{eb['>=14px']['hit']}/{eb['>=14px']['gt']} 8-14:{eb['8-14px']['hit']}/{eb['8-14px']['gt']} <8:{eb['<8px']['hit']}/{eb['<8px']['gt']}"
        )

    # Check actual raw min/max across val=135
    model.eval()
    raws = []
    with torch.no_grad():
        for imgs, _, _ in val_loader:
            raws.append(model(imgs.to(device)).cpu())
    ra = torch.cat(raws, dim=0)
    print(f"Val raw global range: [{float(ra.min()):.4f}, {float(ra.max()):.4f}]")
    print("========================================================================================")

    print(f"\nPackaging into {pkg_dir} ...")
    build_vipnano_package_v3(
        save_path, pkg_dir, args.reg_clamp, args.output_clamp,
        drop_f13=not args.keep_f13, keep_n4_2conv=not args.slim_n4, calib_count=args.calib_count,
    )


if __name__ == "__main__":
    main()
