"""S5M2 VIPNano-DI v4: Top-Left Letterbox + Compact-Range + Dead-Channel-Fixed + 1RHorizon Exact Contract.

Upgrades over v3 / v3_camready (all existing .pt weights and vipnano_pkg* dirs stay untouched):
1. Exact 1RHorizon on-camera letterbox:
   - Strictly top-left (0, 0) aligned with black bars ONLY at bottom/right.
   - Val & calib use exact 3:2 active frame (320x212 + 44px bottom bar).
   - Train mixes 3:2 (75%), 16:9 (15%, 320x180), and 4:3 (10%, 320x240) top-left frames.
2. Source-level MobileNetV2 DWConv dead-channel fix (before fine-tuning):
   - Identifies any mv2_c3 / stage4 DWConv+BN channel whose fused weight |w| > cap (8.0)
     and raises its bn.running_var floor during init so fine-tuning adapts cleanly without
     needing post-hoc scalar weight clamping.
3. Compact output dynamic range (NO tail Clip in deploy ONNX -> stays UINT8, never FP16!):
   - Adds smooth quadratic range penalty targeting raw reg inside [-2.4, +2.4], so the shared
     UINT8 output scale drops from ~0.0285 (v3_camready, ~35 Sigmoid steps) toward ~0.020
     (~50 Sigmoid steps, matching stock 0.018..0.025!).
4. Exact 1RHorizon decode evaluation & checkpoint selection:
   - Scores checkpoints directly with the firmware decoder:
     no sigmoid (already in NPU), no +0.5, score = obj * cls > thr, NMS IoU=0.30, Top-10/cls,
     evaluated across the real firmware gates 0.15 / 0.30 / 0.70.
5. Built-in obj temperature sharpening sweep (alpha in {1.0, 1.25, 1.50, 1.75}):
   - Folds chosen alpha directly into obj_preds[i] Conv2d weight & bias (ZERO extra ops!)
     before placing Sigmoid on ch[4:7] in deploy ONNX.
6. Separate outputs ONLY:
   - Weights: weights/s5m2_yolox320_vip_v4_best.pt
   - Package: weights/vipnano_pkg_v4/ (deploy ONNX [1,1680,7], 150 top-left calib_imgs,
     inputmeta.yml, run_acuity_compile.sh, inspect_nbg.py, audit report).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import s5m2_yolox_320_kd as kd_mod  # noqa: E402
import s5m2_yolox_320_vip as vip  # noqa: E402
import s5m2_yolox_320_vip_v3 as v3  # noqa: E402

IMG_W, IMG_H = 320, 256
ASPECT_ACTIVE_H = {"3:2": 212, "16:9": 180, "4:3": 240}
VIPNANO_V4_SAFE_OPS = v3.VIPNANO_SAFE_OPS | {"Sigmoid", "Transpose"}


def letterbox_topleft_s5m2(
    bgr: np.ndarray,
    active_h: int = 212,
    simulate_nv12: bool = True,
) -> tuple[np.ndarray, float, float, float]:
    """Exact 1RHorizon top-left (0, 0) letterbox into 320x256 (black bars bottom/right only)."""
    oh, ow = bgr.shape[:2]
    scale = min(float(IMG_W) / max(1, ow), float(active_h) / max(1, oh))
    nw = max(1, min(IMG_W, int(round(ow * scale))))
    nh = max(1, min(active_h, int(round(oh * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (nw, nh), interpolation=interp)
    canvas = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    canvas[0:nh, 0:nw] = resized
    if simulate_nv12:
        canvas = vip.simulate_nv12_bgr(canvas)
    return canvas, scale, 0.0, 0.0


class FursuitS5M2V4Dataset(Dataset):
    """RAM-cached top-left letterbox dataset (mixed 3:2 / 16:9 / 4:3 in train, exact 3:2 in val)."""

    def __init__(self, split: str, augment: bool = False, cache_max_side: int = 640) -> None:
        self.img_dir = vip.DATASET_DIR / "images" / split
        self.lbl_dir = vip.DATASET_DIR / "labels" / split
        self.augment = augment
        self.cache: list[tuple[np.ndarray, np.ndarray]] = []
        self.neg_count = 0

        for img_p in sorted(self.img_dir.glob("*.jpg")):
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
            if len(gt_arr) == 0:
                self.neg_count += 1
            self.cache.append((bgr, gt_arr))

        if not self.cache:
            raise SystemExit(f"No samples found in {self.img_dir}")

    def __len__(self) -> int:
        return len(self.cache)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        bgr_src, gt_src = self.cache[i]
        bgr = bgr_src.copy()
        gt = gt_src.copy()
        oh, ow = bgr.shape[:2]
        active_h = 212

        if self.augment:
            # Mix camera aspect ratios matching on-camera top-left active heights
            r_asp = random.random()
            if r_asp < 0.75:
                active_h = 212  # 3:2
            elif r_asp < 0.90:
                active_h = 180  # 16:9
            else:
                active_h = 240  # 4:3

            if random.random() < 0.5:
                bgr = cv2.flip(bgr, 1)
                if len(gt):
                    gt[:, 1] = ow - gt[:, 1]

            # Mild zoom-out bias creates more 8-14px eyes while preserving framing
            if random.random() < 0.65:
                sc = random.uniform(0.60, 1.25)
                nh, nw = max(32, int(oh * sc)), max(32, int(ow * sc))
                bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
                if len(gt):
                    gt[:, 1:5] *= sc
                oh, ow = nh, nw

            # Exposure / brightness / contrast / saturation jitter
            if random.random() < 0.70:
                alpha = random.uniform(0.72, 1.28)
                beta = random.uniform(-22, 22)
                bgr = np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            if random.random() < 0.30:
                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.82, 1.18), 0, 255)
                bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

            # Mild defocus/motion blur augmentation (~12%) to improve real-AF robustness
            if random.random() < 0.12:
                k = random.choice([3, 5])
                bgr = cv2.GaussianBlur(bgr, (k, k), random.uniform(0.4, 1.2))

        canvas, scale, dx, dy = letterbox_topleft_s5m2(bgr, active_h=active_h, simulate_nv12=True)
        gt = vip.FursuitS5M2KDDataset._transform_boxes(gt, scale, dx, dy)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        return torch.from_numpy(rgb), torch.from_numpy(gt)


def collate_v4(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    gts = [b[1] for b in batch]
    return imgs, gts


@torch.no_grad()
def heal_dwconv_bn_dead_channels(model: nn.Module, cap: float = 8.0) -> int:
    """Fix MobileNetV2 DWConv+BN tiny-variance dead channels at the source (before fine-tuning)."""
    healed = 0
    for prefix in ("mv2_c3", "stage4"):
        root = getattr(model, prefix, None)
        if root is None:
            continue
        for m in root.modules():
            if not isinstance(m, nn.Sequential) or len(m) < 2:
                continue
            conv, bn = m[0], m[1]
            if not (isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d)):
                continue
            if conv.groups != conv.in_channels or conv.groups <= 1:
                continue
            # Effective fused per-channel L-inf weight magnitude
            inv_std = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
            w_eff = conv.weight.detach() * inv_std.view(-1, 1, 1, 1)
            ch_max = w_eff.abs().amax(dim=(1, 2, 3))
            bad = ch_max > cap
            if bad.any():
                # Raise running_var so fused |w| lands at cap (preserving direction & relative ratio)
                w_raw_max = conv.weight.detach().abs().amax(dim=(1, 2, 3)).clamp(min=1e-12)
                gamma_abs = bn.weight.detach().abs().clamp(min=1e-12)
                req_std = (w_raw_max * gamma_abs) / cap
                req_var = (req_std * req_std - bn.eps).clamp(min=1e-4)
                # Shift bias gently? No — dead channels have near-zero activations; update var only.
                old_v = bn.running_var[bad].clone()
                bn.running_var[bad] = torch.maximum(old_v, req_var[bad])
                healed += int(bad.sum().item())
    return healed


@torch.no_grad()
def audit_fused_dwconv_max(model: nn.Module) -> tuple[float, list[tuple[str, float]]]:
    """Check max fused DWConv+BN scalar weight magnitude across the entire network."""
    worst = 0.0
    hits: list[tuple[str, float]] = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Sequential) and len(m) >= 2 and isinstance(m[0], nn.Conv2d) and isinstance(m[1], nn.BatchNorm2d):
            conv, bn = m[0], m[1]
            if conv.groups == conv.in_channels and conv.groups > 1:
                inv_std = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                w_eff = conv.weight * inv_std.view(-1, 1, 1, 1)
                mx = float(w_eff.abs().max().item())
                worst = max(worst, mx)
                if mx > 8.0:
                    hits.append((name, mx))
    hits.sort(key=lambda t: t[1], reverse=True)
    return worst, hits


class S5M2YoloX320VIPV4CamReadyDeploy(nn.Module):
    """Exact 1RHorizon deploy graph: /255 folded, NO tail Clip, optional fused obj alpha, Sigmoid on ch[4:7]."""

    def __init__(self, base: v3.S5M2YoloX320VIPV3, obj_alpha: float = 1.0, obj_pivot: float = 0.0) -> None:
        super().__init__()
        self.obj_alpha = float(obj_alpha)
        self.obj_pivot = float(obj_pivot)
        # Clone without clamps so NO tail Clip ops are emitted (prevents Acuity 6.0.12 FP16 promotion!)
        tmp = copy.deepcopy(base)
        tmp.reg_clamp = 0.0
        tmp.output_clamp = 0.0
        self.core = v3.S5M2YoloX320VIPV3Deploy(tmp)
        self.core.reg_clamp = 0.0
        self.core.output_clamp = 0.0

        # Fold obj temperature sharpening alpha * (obj - pivot) directly into obj_preds[i] (zero extra ops!)
        if abs(self.obj_alpha - 1.0) > 1e-6 or abs(self.obj_pivot) > 1e-6:
            with torch.no_grad():
                for conv in self.core.obj_preds:
                    conv.weight.mul_(self.obj_alpha)
                    conv.bias.copy_((conv.bias - self.obj_pivot) * self.obj_alpha)

    def clamp_fused_dwconv(self, cap: float = 8.0) -> int:
        """Clamp fused DWConv+BN weights inside mv2_c3/stage4 (post-fold) to kill 200x PTQ blowup."""
        n_clamped = 0
        with torch.no_grad():
            for name, m in self.core.named_modules():
                if isinstance(m, nn.Sequential) and len(m) >= 2 and isinstance(m[0], nn.Conv2d) and isinstance(m[1], nn.BatchNorm2d):
                    conv, bn = m[0], m[1]
                    if conv.groups == conv.in_channels and conv.groups > 1 and (name.startswith("mv2_c3") or name.startswith("stage4")):
                        inv_std = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                        w_eff = conv.weight * inv_std.view(-1, 1, 1, 1)
                        mask = w_eff.abs() > cap
                        if mask.any():
                            n_clamped += int(mask.sum().item())
                            # Fuse into Conv2d + Identity so exported ONNX has strictly bounded weights
                            b_old = conv.bias if conv.bias is not None else torch.zeros(conv.out_channels, device=conv.weight.device)
                            b_eff = (b_old - bn.running_mean) * inv_std + bn.bias
                            new_c = nn.Conv2d(
                                conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                                conv.padding, conv.dilation, conv.groups, bias=True,
                            ).to(conv.weight.device)
                            new_c.weight.copy_(w_eff.clamp(-cap, cap))
                            new_c.bias.copy_(b_eff)
                            m[0] = new_c
                            m[1] = nn.Identity()
        return n_clamped

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply Sigmoid per scale BEFORE concatenating with reg so reg tensors NEVER inherit
        # raw obj/cls logit ranges ([-8.7, +5.9]) inside Acuity Concat range propagation!
        c = self.core
        c3 = c.mv2_c3(c.stem_early(x))
        c4 = c.stage4(c3)
        c5 = c.stage5(c4)
        p4 = c.fpn4(torch.cat([F.interpolate(c5, size=c4.shape[2:], mode="nearest"), c.lat4(c4)], dim=1))
        p3 = c.fpn3(torch.cat([F.interpolate(p4, size=c3.shape[2:], mode="nearest"), c.lat3(c3)], dim=1))
        n4 = c.pan4(torch.cat([c.down3(p3), p4], dim=1))
        n5 = c.pan5(torch.cat([c.down4(n4), c5], dim=1))

        outs = []
        for i, feat in enumerate((p3, n4, n5)):
            rf = c.reg_stems[i](feat)
            cf = c.cls_stems[i](feat)
            reg = c.reg_preds[i](rf)
            obj_p = torch.sigmoid(c.obj_preds[i](rf))
            cls_p = torch.sigmoid(c.cls_preds[i](cf))
            outs.append(torch.cat([reg, obj_p, cls_p], dim=1).flatten(2))
        return torch.cat(outs, dim=2).permute(0, 2, 1)  # [B, 1680, 7] -> NBG [7, 1680, 1]


def compute_loss_v4(
    raw: torch.Tensor,
    gt_targets: list[torch.Tensor],
    gx: torch.Tensor,
    gy: torch.Tensor,
    gs: torch.Tensor,
    eye_weight: float = 2.2,
    small_eye_boost: float = 1.35,
    focal_gamma: float = 1.5,
    iou_obj: bool = True,
    label_smooth: float = 0.01,
    max_box_dist: float = 2.0,
    reg_bound: float = 2.35,
    logit_bound: float = 3.2,
    range_pen_weight: float = 0.25,
    obj_sharp_alpha: float = 1.5,
) -> torch.Tensor:
    """Vectorized loss targeting compact raw range (for fine UINT8 scale) + confident obj separation."""
    device = raw.device
    B = raw.shape[0]
    p = raw.permute(0, 2, 1)  # [B, 1680, 7]

    cx_p = (p[..., 0] + gx) * gs
    cy_p = (p[..., 1] + gy) * gs
    bw_p = torch.exp(p[..., 2].clamp(-2.5, 3.0)) * gs
    bh_p = torch.exp(p[..., 3].clamp(-2.5, 3.0)) * gs
    pred_xyxy = torch.stack([cx_p - bw_p * 0.5, cy_p - bh_p * 0.5, cx_p + bw_p * 0.5, cy_p + bh_p * 0.5], dim=-1)

    grid_cx_np = ((gx + 0.5) * gs).detach().cpu().numpy()
    grid_cy_np = ((gy + 0.5) * gs).detach().cpu().numpy()
    gs_np = gs.detach().cpu().numpy()

    b_list, a_list, box_list, cls_list, cw_list = [], [], [], [], []
    obj_t_np = np.zeros((B, 1680), dtype=np.float32)
    obj_w_np = np.ones((B, 1680), dtype=np.float32)
    num_pos = 0.0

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
        in_b = (
            (grid_cx_np >= x1) & (grid_cx_np <= x2) & (grid_cy_np >= y1) & (grid_cy_np <= y2)
            & (dx <= max_box_dist * gs_np) & (dy <= max_box_dist * gs_np)
        )
        idx = np.nonzero(sok & (in_c | in_b))[0]
        if len(idx) == 0:
            d2 = np.where(sok, dx * dx + dy * dy, 1e12)
            idx = np.array([int(np.argmin(d2))], dtype=np.int64)
        return idx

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
            obj_w_np[b, idx] = np.maximum(obj_w_np[b, idx], cw)
            if not iou_obj:
                obj_t_np[b, idx] = 1.0
            num_pos += n * cw

    denom = max(1.0, num_pos)
    if b_list:
        bi = torch.from_numpy(np.concatenate(b_list)).to(device)
        ai = torch.from_numpy(np.concatenate(a_list)).to(device)
        tbox = torch.from_numpy(np.concatenate(box_list)).to(device)
        tcls = torch.from_numpy(np.concatenate(cls_list)).to(device)
        tcw = torch.from_numpy(np.concatenate(cw_list)).to(device)

        pbox = pred_xyxy[bi, ai]
        pcls = p[bi, ai, 5:7]
        cious = vip.box_ciou_pair(pbox, tbox)
        loss_iou = ((1.0 - cious) * tcw).sum() / denom
        loss_cls = (F.binary_cross_entropy_with_logits(pcls, tcls, reduction="none").sum(dim=1) * tcw).sum() / denom
        if iou_obj:
            c_np = cious.detach().cpu().numpy().clip(0.35, 0.99)
            # Mild sharpening toward confident positives on high-IoU anchors
            if obj_sharp_alpha > 1.0:
                c_np = np.power(c_np, 1.0 / obj_sharp_alpha).clip(0.35, 0.99)
            bn = np.concatenate(b_list)
            an = np.concatenate(a_list)
            np.maximum.at(obj_t_np, (bn, an), c_np)
    else:
        loss_iou = torch.tensor(0.0, device=device)
        loss_cls = torch.tensor(0.0, device=device)

    obj_t = torch.from_numpy(obj_t_np).to(device)
    obj_w = torch.from_numpy(obj_w_np).to(device)
    obj_logits = p[..., 4]
    raw_obj_bce = F.binary_cross_entropy_with_logits(obj_logits, obj_t, reduction="none")
    if focal_gamma > 0.0:
        pt_err = torch.abs(obj_t - torch.sigmoid(obj_logits))
        neg_mask = obj_t < 0.05
        focal_w = torch.where(neg_mask, pt_err.pow(focal_gamma), torch.ones_like(pt_err))
        loss_obj = (raw_obj_bce * obj_w * focal_w).sum() / denom
    else:
        loss_obj = (raw_obj_bce * obj_w).sum() / denom

    # Smooth range penalty on RAW unclamped reg so deploy ONNX (without tail Clip!) gets fine UINT8 scale!
    pen_reg_xy = F.relu(raw[:, 0:2, :].abs() - reg_bound).pow(2).mean()
    pen_reg_hi = F.relu(raw[:, 2:4, :] - reg_bound).pow(2).mean()
    pen_reg_lo = F.relu(-raw[:, 2:4, :] - 1.80).pow(2).mean()
    pen_logit = F.relu(raw[:, 4:7, :].abs() - logit_bound).pow(2).mean()
    # Small global peak penalty to pull outliers inward
    reg_max_pen = F.relu(raw[:, 0:4, :].abs().amax() - (reg_bound + 0.15)).pow(2)
    loss_pen = range_pen_weight * (pen_reg_xy + pen_reg_hi + pen_reg_lo + 0.25 * pen_logit) + 0.04 * reg_max_pen

    return 5.0 * loss_iou + 1.25 * loss_obj + loss_cls + loss_pen


def box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + bb - inter + 1e-9)


def decode_1rhorizon_exact(
    out_1680x7_prob: np.ndarray,
    gx_np: np.ndarray,
    gy_np: np.ndarray,
    gs_np: np.ndarray,
    conf_thr: float,
    raw_u8: np.ndarray | None = None,
    zp: int = 128,
    nms_iou: float = 0.30,
    top_k: int = 10,
) -> list[list[tuple[float, np.ndarray]]]:
    per_cls: list[list[tuple[float, np.ndarray]]] = [[], []]
    obj = out_1680x7_prob[:, 4]
    for c in (0, 1):
        sc_arr = obj * out_1680x7_prob[:, 5 + c]
        mask = sc_arr > conf_thr
        if raw_u8 is not None:
            mask &= (raw_u8[:, 4] != zp)
        idxs = np.nonzero(mask)[0]
        if len(idxs) == 0:
            continue
        order = idxs[np.argsort(-sc_arr[idxs])]
        kept: list[tuple[float, np.ndarray]] = []
        for i in order:
            s = float(gs_np[i])
            cx = (float(gx_np[i]) + float(out_1680x7_prob[i, 0])) * s
            cy = (float(gy_np[i]) + float(out_1680x7_prob[i, 1])) * s
            bw = float(np.exp(np.clip(out_1680x7_prob[i, 2], -10.0, 10.0))) * s
            bh = float(np.exp(np.clip(out_1680x7_prob[i, 3], -10.0, 10.0))) * s
            box = np.array([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], dtype=np.float32)
            if any(box_iou_xyxy(box, b2) > nms_iou for _, b2 in kept):
                continue
            kept.append((float(sc_arr[i]), box))
            if len(kept) >= top_k:
                break
        per_cls[c] = kept
    return per_cls


@torch.no_grad()
def predict_val_logits(model: nn.Module, val_loader: DataLoader, device: torch.device) -> tuple[np.ndarray, list[np.ndarray]]:
    model.eval()
    outs = []
    gts = []
    for imgs, gt_list in val_loader:
        y = model(imgs.to(device)).permute(0, 2, 1).cpu().numpy()  # [B, 1680, 7]
        outs.append(y)
        gts.extend([g.numpy() for g in gt_list])
    return np.concatenate(outs, axis=0), gts


def eval_1rhorizon_gates(
    logits_all: np.ndarray,
    gts: list[np.ndarray],
    gx_np: np.ndarray,
    gy_np: np.ndarray,
    gs_np: np.ndarray,
    obj_alpha: float = 1.0,
    obj_pivot: float = 0.0,
    sim_u8: bool = True,
    thresholds: tuple[float, ...] = (0.15, 0.30, 0.70),
) -> dict:
    # Build deploy-equivalent array: reg untouched + sigmoid((obj-pivot)*alpha), sigmoid(cls)
    arr = logits_all.copy()
    obj_l = (arr[:, :, 4] - obj_pivot) * obj_alpha
    arr[:, :, 4] = 1.0 / (1.0 + np.exp(-np.clip(obj_l, -40.0, 40.0)))
    arr[:, :, 5:7] = 1.0 / (1.0 + np.exp(-np.clip(arr[:, :, 5:7], -40.0, 40.0)))

    raw_lo = float(arr.min())
    raw_hi = float(arr.max())
    scale = max(1e-6, (raw_hi - raw_lo) / 255.0)
    zp = int(max(0, min(255, round(-raw_lo / scale))))

    res = {"range": (raw_lo, raw_hi), "scale": scale, "zp": zp, "sig_steps": int(round(1.0 / scale)), "gates": {}}
    for thr in thresholds:
        tp, fp, gt_c = [0, 0], [0, 0], [0, 0]
        neg_tot, neg_tn, neg_fp = 0, 0, 0
        eye_814_hit, eye_814_gt = 0, 0
        for i in range(len(gts)):
            out_i = arr[i]
            if sim_u8:
                q_i = np.clip(np.round(out_i / scale + zp), 0, 255).astype(np.uint8)
                use_i = (q_i.astype(np.float32) - float(zp)) * scale
            else:
                q_i, use_i = None, out_i
            dets = decode_1rhorizon_exact(use_i, gx_np, gy_np, gs_np, conf_thr=thr, raw_u8=q_i, zp=zp)
            gt = gts[i]
            is_neg = len(gt) == 0
            if is_neg:
                neg_tot += 1
                nfp = len(dets[0]) + len(dets[1])
                neg_fp += nfp
                if nfp == 0:
                    neg_tn += 1
            for c in (0, 1):
                g_cls = gt[gt[:, 0] == c] if len(gt) else np.zeros((0, 5), dtype=np.float32)
                g_boxes = [
                    np.array([g[1] - g[3] * 0.5, g[2] - g[4] * 0.5, g[1] + g[3] * 0.5, g[2] + g[4] * 0.5], dtype=np.float32)
                    for g in g_cls
                ]
                gt_c[c] += len(g_boxes)
                used = [False] * len(g_boxes)
                for _sc, dbox in dets[c]:
                    bi, bj = 0.0, -1
                    for j, gb in enumerate(g_boxes):
                        if used[j]:
                            continue
                        iou = box_iou_xyxy(dbox, gb)
                        if iou > bi:
                            bi, bj = iou, j
                    if bj >= 0 and bi >= 0.50:
                        tp[c] += 1
                        used[bj] = True
                    else:
                        fp[c] += 1
                if c == 1:
                    for j, g in enumerate(g_cls):
                        if 8.0 <= max(float(g[3]), float(g[4])) < 14.0:
                            eye_814_gt += 1
                            if used[j]:
                                eye_814_hit += 1
        hp = 100.0 * tp[0] / max(1, tp[0] + fp[0])
        hr = 100.0 * tp[0] / max(1, gt_c[0])
        ep = 100.0 * tp[1] / max(1, tp[1] + fp[1])
        er = 100.0 * tp[1] / max(1, gt_c[1])
        hf1 = 2 * hp * hr / max(1e-6, hp + hr)
        ef1 = 2 * ep * er / max(1e-6, ep + er)
        res["gates"][thr] = {
            "H": (hp, hr, hf1),
            "E": (ep, er, ef1),
            "neg_tn": neg_tn,
            "neg_tot": neg_tot,
            "neg_fp": neg_fp,
            "e814": (eye_814_hit, eye_814_gt),
        }
    return res


def export_calibration_set_v4(out_dir: Path, count: int = 150, seed: int = 42) -> dict:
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
        canvas, _, _, _ = letterbox_topleft_s5m2(bgr, active_h=212, simulate_nv12=True)
        dst = calib_dir / f"calib_{idx:03d}.jpg"
        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if ok:
            dst.write_bytes(buf.tobytes())
            lines.append(f"calib_imgs/{dst.name}")

    (out_dir / "dataset.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    inputmeta = (ROOT / "weights" / "vipnano_pkg_v3_camready" / "inputmeta.yml").read_text(encoding="utf-8")
    (out_dir / "inputmeta.yml").write_text(inputmeta, encoding="utf-8")
    return {"total": len(lines), "pos": target_pos, "neg": target_neg}


def build_vipnano_package_v4(
    weights_path: Path,
    out_dir: Path,
    obj_alpha: float = 1.0,
    obj_pivot: float = 0.0,
    calib_count: int = 150,
    quant_algo: str = "normal",
) -> dict:
    import onnx

    out_dir.mkdir(parents=True, exist_ok=True)
    base = v3.S5M2YoloX320VIPV3(
        num_classes=2, pretrained=False,
        reg_clamp=0.0, output_clamp=0.0,
        drop_f13=True, keep_n4_2conv=True,
    ).eval()
    base.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    worst_dw, bad_dw = audit_fused_dwconv_max(base)
    print(f"[v4 export] Fused DWConv max |w| = {worst_dw:.3f} (layers > 8.0: {bad_dw})")

    deploy = S5M2YoloX320VIPV4CamReadyDeploy(base, obj_alpha=obj_alpha, obj_pivot=obj_pivot).eval()
    test_in = torch.rand(1, 3, IMG_H, IMG_W)
    with torch.no_grad():
        y_pre_cap = deploy(test_in * 255.0).clone()
    n_dw_clamped = deploy.clamp_fused_dwconv(cap=8.0)
    with torch.no_grad():
        y_base = base(test_in).permute(0, 2, 1)
        y_ref = torch.cat(
            [
                y_base[:, :, 0:4],
                torch.sigmoid(torch.cat([(y_base[:, :, 4:5] - obj_pivot) * obj_alpha, y_base[:, :, 5:7]], dim=2)),
            ],
            dim=2,
        )
        y_dep = deploy(test_in * 255.0)
    cap_corr = float(np.corrcoef(y_pre_cap.numpy().reshape(-1), y_dep.numpy().reshape(-1))[0, 1])
    max_diff = float((y_ref - y_dep).abs().max().item())
    n_params = sum(p.numel() for p in deploy.parameters())
    print(f"[v4 export] Clamped {n_dw_clamped} fused DWConv scalar weights to [-8, +8] (post-cap corr={cap_corr:.6f})")

    onnx_path = out_dir / "s5m2_yolox320_vip_v4_deploy.onnx"
    torch.onnx.export(
        deploy, test_in * 255.0, str(onnx_path),
        input_names=["input"], output_names=["output_1680x7"],
        opset_version=13, dynamo=False, do_constant_folding=True,
    )
    m_onnx = onnx.load(str(onnx_path))
    onnx.checker.check_model(m_onnx)
    ops = sorted({n.op_type for n in m_onnx.graph.node})
    in_shape = [d.dim_value for d in m_onnx.graph.input[0].type.tensor_type.shape.dim]
    out_shape = [d.dim_value for d in m_onnx.graph.output[0].type.tensor_type.shape.dim]
    print(f"[v4 export] ONNX={onnx_path.name} ({onnx_path.stat().st_size:,} B) in={in_shape} out={out_shape} fold_diff={max_diff:.2e}")
    print(f"[v4 export] ONNX ops: {', '.join(ops)}")

    calib_info = export_calibration_set_v4(out_dir, count=calib_count)

    # Generate LF run_acuity_compile.sh pointing to vipnano_pkg_v4 & configurable quant algorithm
    src_pkg = ROOT / "weights" / "vipnano_pkg"
    src_sh = (src_pkg / "run_acuity_compile.sh").read_text(encoding="utf-8")
    v4_sh = src_sh.replace('NAME="s5m2_yolox320_vip"', 'NAME="s5m2_yolox320_vip_v4"')
    v4_sh = v4_sh.replace("s5m2_yolox320_vip_deploy.onnx", "s5m2_yolox320_vip_v4_deploy.onnx")
    v4_sh = v4_sh.replace("--iterations 120", f"--iterations {calib_info['total']}")
    v4_sh = v4_sh.replace("120 iters", f"{calib_info['total']} iters")
    if quant_algo:
        v4_sh = v4_sh.replace(
            "--qtype uint8 \\",
            f"--qtype uint8 \\\n  --algorithm {quant_algo} \\",
        )
    sh_path = out_dir / "run_acuity_compile.sh"
    sh_path.write_bytes(v4_sh.replace("\r\n", "\n").encode("utf-8"))
    shutil.copy2(src_pkg / "inspect_nbg.py", out_dir / "inspect_nbg.py")

    meta = {
        "weights": weights_path.name,
        "onnx": onnx_path.name,
        "obj_alpha": obj_alpha,
        "obj_pivot": obj_pivot,
        "quant_algo": quant_algo,
        "params": n_params,
        "fold_max_diff": max_diff,
        "worst_fused_dw": worst_dw,
        "ops": ops,
        "calib": calib_info,
    }
    (out_dir / "v4_export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-weights", default=str(ROOT / "weights" / "s5m2_yolox320_vip_v3_best.pt"))
    parser.add_argument("--save-path", default=str(ROOT / "weights" / "s5m2_yolox320_vip_v4_best.pt"))
    parser.add_argument("--pkg-dir", default=str(ROOT / "weights" / "vipnano_pkg_v4"))
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--eye-weight", type=float, default=2.2)
    parser.add_argument("--kd-best-weight", type=float, default=0.0, help="Disabled by default (kd_best is centered, not topleft)")
    parser.add_argument("--reg-bound", type=float, default=2.35)
    parser.add_argument("--logit-bound", type=float, default=3.20)
    parser.add_argument("--range-pen-weight", type=float, default=0.25)
    parser.add_argument("--obj-sharp-alpha", type=float, default=1.50)
    parser.add_argument("--dw-cap", type=float, default=8.0)
    parser.add_argument("--calib-count", type=int, default=150)
    parser.add_argument("--quant-algo", default="normal", choices=["normal", "kl_divergence", "moving_average"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--obj-alpha", type=float, default=-1.0, help="If >0, force this alpha on export")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    save_path = Path(args.save_path)
    pkg_dir = Path(args.pkg_dir)
    # Hard safety guards: never overwrite older checkpoints or packages
    for forbidden in (
        "s5m2_yolox320_vip_best.pt",
        "s5m2_yolox320_vip_v2_best.pt",
        "s5m2_yolox320_vip_v3_best.pt",
    ):
        assert save_path.name != forbidden, f"Refusing to overwrite {forbidden}!"
    for forbidden_dir in ("vipnano_pkg", "vipnano_pkg_v3", "vipnano_pkg_v3_ptqfix", "vipnano_pkg_v3_camready"):
        assert pkg_dir.resolve() != (ROOT / "weights" / forbidden_dir).resolve(), f"Refusing to overwrite {forbidden_dir}!"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gx, gy, gs = vip.make_grid(device)
    gx_np, gy_np, gs_np = gx.cpu().numpy(), gy.cpu().numpy(), gs.cpu().numpy()

    val_ds = FursuitS5M2V4Dataset("val", augment=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, collate_fn=collate_v4, num_workers=0)

    if not args.export_only:
        train_ds = FursuitS5M2V4Dataset("train", augment=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_v4, num_workers=0)
        print(f"v4 Top-Left Dataset: train={len(train_ds)} (neg={train_ds.neg_count}), val={len(val_ds)} (neg={val_ds.neg_count}) | device={device}")

        model = v3.S5M2YoloX320VIPV3(
            num_classes=2, pretrained=False,
            reg_clamp=0.0, output_clamp=0.0,
            drop_f13=True, keep_n4_2conv=True,
        ).to(device)
        init_p = Path(args.init_weights)
        assert init_p.exists(), f"Init weights missing: {init_p}"
        model.load_state_dict(torch.load(init_p, map_location=device, weights_only=True), strict=True)
        healed = heal_dwconv_bn_dead_channels(model, cap=args.dw_cap)
        worst_dw, bad_dw = audit_fused_dwconv_max(model)
        print(f"Loaded {init_p.name} -> healed {healed} DWConv BN dead channel(s) (cap={args.dw_cap}); max fused DWConv |w| = {worst_dw:.3f} (bad={bad_dw})")

        # Baseline (ep 0) on exact top-left 1RHorizon decoder
        l0, gts = predict_val_logits(model, val_loader, device)
        b0 = eval_1rhorizon_gates(l0, gts, gx_np, gy_np, gs_np, obj_alpha=1.0, sim_u8=True)
        g030, g070 = b0["gates"][0.30], b0["gates"][0.70]
        print(
            f"Ep   0 [INIT] | range=[{b0['range'][0]:.3f},{b0['range'][1]:.3f}] sc={b0['scale']:.5f}({b0['sig_steps']}st) | "
            f"@0.30 H {g030['H'][0]:4.1f}/{g030['H'][1]:4.1f} E {g030['E'][0]:4.1f}/{g030['E'][1]:4.1f} Neg {g030['neg_tn']}/{g030['neg_tot']}({g030['neg_fp']}) | "
            f"@0.70 H {g070['H'][0]:4.1f}/{g070['H'][1]:4.1f} E {g070['E'][0]:4.1f}/{g070['E'][1]:4.1f} Neg {g070['neg_tn']}/{g070['neg_tot']}({g070['neg_fp']})",
            flush=True,
        )

        backbone_params = list(model.mv2_c3.parameters()) + list(model.stage4.parameters())
        backbone_ids = {id(p) for p in backbone_params}
        head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
        opt = torch.optim.AdamW(
            [{"params": backbone_params, "lr": args.lr * 0.25}, {"params": head_params, "lr": args.lr}],
            weight_decay=2e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-5)
        ema = vip.ModelEMA(model, decay=0.990)

        best_score = -1.0
        best_ep = 0
        t0 = time.monotonic()

        for ep in range(1, args.epochs + 1):
            model.train()
            tot_loss = 0.0
            for imgs, gts_b in train_loader:
                imgs = imgs.to(device)
                raw = model(imgs)
                loss = compute_loss_v4(
                    raw, gts_b, gx, gy, gs,
                    eye_weight=args.eye_weight,
                    reg_bound=args.reg_bound,
                    logit_bound=args.logit_bound,
                    range_pen_weight=args.range_pen_weight,
                    obj_sharp_alpha=args.obj_sharp_alpha,
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
                ema.update(model)
                tot_loss += float(loss.item())
            sched.step()

            if ep == 1 or ep % 5 == 0 or ep == args.epochs:
                eval_m = ema.ema if ep >= 10 else model
                lv, gts = predict_val_logits(eval_m, val_loader, device)
                ev = eval_1rhorizon_gates(lv, gts, gx_np, gy_np, gs_np, obj_alpha=1.0, sim_u8=True)
                g030, g070 = ev["gates"][0.30], ev["gates"][0.70]
                g015 = ev["gates"][0.15]
                neg70 = g070["neg_tn"] / max(1, g070["neg_tot"])
                neg30 = g030["neg_tn"] / max(1, g030["neg_tot"])
                # Prioritize real camera 0.70 gate F1 + 0.30 F1 + hard-neg cleanliness + fine UINT8 scale bonus
                scale_bonus = max(0.0, min(1.0, (0.030 - ev["scale"]) / 0.012)) * 3.0
                score = (
                    0.45 * (0.55 * g070["E"][2] + 0.45 * g070["H"][2])
                    + 0.35 * (0.55 * g030["E"][2] + 0.45 * g030["H"][2])
                    + 0.12 * (100.0 * neg70)
                    + 0.08 * (100.0 * neg30)
                    + scale_bonus
                )
                mark = ""
                if ep >= 10 and score > best_score:
                    best_score = score
                    best_ep = ep
                    torch.save(eval_m.state_dict(), save_path)
                    mark = " *BEST*"
                print(
                    f"Ep {ep:2d}/{args.epochs} {time.monotonic()-t0:4.0f}s loss={tot_loss/len(train_loader):.3f} | "
                    f"rng=[{ev['range'][0]:5.2f},{ev['range'][1]:4.2f}] sc={ev['scale']:.4f}({ev['sig_steps']:2d}st) | "
                    f"@0.30 H {g030['H'][0]:4.1f}/{g030['H'][1]:4.1f} E {g030['E'][0]:4.1f}/{g030['E'][1]:4.1f} N{g030['neg_tn']}({g030['neg_fp']:2d}) | "
                    f"@0.70 H {g070['H'][0]:4.1f}/{g070['H'][1]:4.1f} E {g070['E'][0]:4.1f}/{g070['E'][1]:4.1f} N{g070['neg_tn']}({g070['neg_fp']:2d}) "
                    f"[@0.15 N{g015['neg_tn']}({g015['neg_fp']:2d})]{mark}",
                    flush=True,
                )
        print(f"\nv4 fine-tune complete in {time.monotonic()-t0:.1f}s (best_ep={best_ep}, best_score={best_score:.2f}).")

    # Reload best v4 checkpoint & sweep obj temperature sharpening alpha
    model = v3.S5M2YoloX320VIPV3(
        num_classes=2, pretrained=False,
        reg_clamp=0.0, output_clamp=0.0,
        drop_f13=True, keep_n4_2conv=True,
    ).to(device).eval()
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True), strict=True)
    lv, gts = predict_val_logits(model, val_loader, device)

    print("\n=== v4 Final Checkpoint: Exact 1RHorizon Top-Left Val=135 (NBG_u8 sim) Alpha Sweep ===")
    best_alpha = 1.0
    best_a_score = -1.0
    for alpha in (1.0, 1.25, 1.50, 1.75):
        ev = eval_1rhorizon_gates(lv, gts, gx_np, gy_np, gs_np, obj_alpha=alpha, sim_u8=True)
        g15, g30, g70 = ev["gates"][0.15], ev["gates"][0.30], ev["gates"][0.70]
        print(
            f"alpha={alpha:.2f} | rng=[{ev['range'][0]:5.2f},{ev['range'][1]:4.2f}] sc={ev['scale']:.5f}({ev['sig_steps']}st) | "
            f"@0.15 H {g15['H'][0]:4.1f}/{g15['H'][1]:4.1f} E {g15['E'][0]:4.1f}/{g15['E'][1]:4.1f} N{g15['neg_tn']}/{g15['neg_tot']}({g15['neg_fp']:2d}) | "
            f"@0.30 H {g30['H'][0]:4.1f}/{g30['H'][1]:4.1f} E {g30['E'][0]:4.1f}/{g30['E'][1]:4.1f} N{g30['neg_tn']}/{g30['neg_tot']}({g30['neg_fp']:2d}) | "
            f"@0.70 H {g70['H'][0]:4.1f}/{g70['H'][1]:4.1f} E {g70['E'][0]:4.1f}/{g70['E'][1]:4.1f} N{g70['neg_tn']}/{g70['neg_tot']}({g70['neg_fp']:2d}) "
            f"e8-14={g70['e814'][0]}/{g70['e814'][1]}"
        )
        # Prefer strong @0.70 & @0.30 F1 while keeping @0.70 NegFP <= 1
        pen_fp = 0.0 if g70["neg_fp"] <= 1 else (g70["neg_fp"] - 1) * 4.0
        a_sc = (0.50 * (0.55 * g70["E"][2] + 0.45 * g70["H"][2])
                + 0.35 * (0.55 * g30["E"][2] + 0.45 * g30["H"][2])
                + 0.15 * (0.55 * g15["E"][2] + 0.45 * g15["H"][2]) - pen_fp)
        if a_sc > best_a_score:
            best_a_score = a_sc
            best_alpha = alpha

    chosen_alpha = args.obj_alpha if args.obj_alpha > 0.0 else best_alpha
    print(f"\nChosen obj_alpha = {chosen_alpha:.2f} (auto-best={best_alpha:.2f})")
    build_vipnano_package_v4(
        save_path, pkg_dir,
        obj_alpha=chosen_alpha, obj_pivot=0.0,
        calib_count=args.calib_count, quant_algo=args.quant_algo,
    )


if __name__ == "__main__":
    main()
