"""USB-C Flow PTP real-time S5M2 Fursuit Head & Eye AF.

Zero Wi-Fi needed. Connects directly to Panasonic LUMIX DC-S5M2 / S5M2X
in PC(Tether) mode over USB-C using WinUSB + libusb (pyusb / libusb-package).

Usage:
  python fursuit_af_usb.py --probe   # Verify USB connection & handshake only
  python fursuit_af_usb.py           # Start live view + Fursuit AF (default 640x432)
  python fursuit_af_usb.py --hd      # Try hidden 1280x720 live view format once

Controls:
  Space      : Toggle Auto Fursuit AF on/off
  , / .      : Switch between candidate eyes / subjects
  Left-click : Manual AF point override
  Q / Esc    : Quit cleanly (sends stop liveview)
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import usb.core
import usb.util

try:
    import libusb_package
except ImportError:
    libusb_package = None

ROOT = Path(__file__).resolve().parent

PANASONIC_VID = 0x04DA
KNOWN_PIDS = (0x2382, 0x2384)

PTP_TYPE_CMD = 1
PTP_TYPE_DATA = 2
PTP_TYPE_RESP = 3

RC_OK = 0x2001
RC_NOT_READY = 0x2015

# Lumix vendor opcodes (from lumix-s5m2x-research)
OC_GET_DEVICE_INFO = 0x1001
OC_OPEN_SESSION = 0x1002
OC_CLOSE_SESSION = 0x1003
OC_LUMIX_OPEN_SESSION = 0x9102
OC_LUMIX_LIVEVIEW = 0x9412      # 0x0D000010 start, 0x0D000011 stop
OC_LUMIX_GET_PARAM = 0x9414
OC_LUMIX_SET_PARAM = 0x9415
OC_LUMIX_TOUCH_AF = 0x9416      # Requires DATA OUT
OC_LUMIX_ACTION = 0x9405        # 0x03000024 OneShot AF
OC_LUMIX_GET_LIVEVIEW = 0x9706


class PtpError(RuntimeError):
    def __init__(self, msg: str, code: int | None = None) -> None:
        super().__init__(msg)
        self.code = code


class LumixUsbPtp:
    def __init__(self, pid: int | None = None, timeout_ms: int = 3000) -> None:
        self.timeout_ms = timeout_ms
        self.tid = 0
        self.lock = threading.Lock()
        backend = libusb_package.get_libusb1_backend() if libusb_package else None

        if pid is not None:
            dev = usb.core.find(idVendor=PANASONIC_VID, idProduct=pid, backend=backend)
        else:
            dev = None
            for cand in KNOWN_PIDS:
                dev = usb.core.find(idVendor=PANASONIC_VID, idProduct=cand, backend=backend)
                if dev is not None:
                    break
            if dev is None:
                dev = usb.core.find(idVendor=PANASONIC_VID, backend=backend)

        if dev is None:
            raise RuntimeError(
                "No Panasonic USB device (0x04DA) found.\n"
                "1) Set S5M2 to Menu -> Setup -> USB -> USB Mode -> PC(Tether).\n"
                "2) On Windows, bind the camera's PTP interface to WinUSB using Zadig."
            )

        self.dev = dev
        self.vid = dev.idVendor
        self.pid = dev.idProduct
        self.ep_out = None
        self.ep_in = None
        self._iface_num = None
        self._claim_ptp_interface()

    def _claim_ptp_interface(self) -> None:
        try:
            self.dev.set_configuration()
        except usb.core.USBError:
            pass

        cfg = self.dev.get_active_configuration()
        ptp_intf = None
        for intf in cfg:
            if (intf.bInterfaceClass, intf.bInterfaceSubClass, intf.bInterfaceProtocol) == (6, 1, 1):
                ptp_intf = intf
                break
        if ptp_intf is None:
            # Fallback to first interface with bulk IN/OUT
            for intf in cfg:
                eps = list(intf)
                has_out = any(usb.util.endpoint_direction(e.bEndpointAddress) == usb.util.ENDPOINT_OUT and usb.util.endpoint_type(e.bmAttributes) == usb.util.ENDPOINT_TYPE_BULK for e in eps)
                has_in = any(usb.util.endpoint_direction(e.bEndpointAddress) == usb.util.ENDPOINT_IN and usb.util.endpoint_type(e.bmAttributes) == usb.util.ENDPOINT_TYPE_BULK for e in eps)
                if has_out and has_in:
                    ptp_intf = intf
                    break

        if ptp_intf is None:
            raise RuntimeError(
                f"Found Panasonic USB device {self.vid:04x}:{self.pid:04x}, but no PTP interface. "
                "Make sure camera USB mode is PC(Tether), not PC(Storage)."
            )

        self._iface_num = ptp_intf.bInterfaceNumber
        usb.util.claim_interface(self.dev, self._iface_num)

        for ep in ptp_intf:
            if usb.util.endpoint_type(ep.bmAttributes) != usb.util.ENDPOINT_TYPE_BULK:
                continue
            if usb.util.endpoint_direction(ep.bEndpointAddress) == usb.util.ENDPOINT_OUT:
                self.ep_out = ep
            else:
                self.ep_in = ep

        if self.ep_out is None or self.ep_in is None:
            raise RuntimeError("Could not find Bulk IN/OUT endpoints on PTP interface.")

    def _next_tid(self) -> int:
        self.tid = (self.tid + 1) & 0xFFFFFFFF
        if self.tid == 0:
            self.tid = 1
        return self.tid

    def _send_container(self, ctype: int, code: int, tid: int, payload: bytes) -> None:
        hdr = struct.pack("<IHHI", 12 + len(payload), ctype, code, tid)
        self.ep_out.write(hdr + payload, timeout=self.timeout_ms)

    def _recv_container(self) -> tuple[int, int, int, bytes]:
        raw = bytes(self.ep_in.read(65536, timeout=self.timeout_ms))
        if len(raw) < 12:
            raise PtpError(f"Short PTP container ({len(raw)} bytes)")
        total_len, ctype, code, tid = struct.unpack_from("<IHHI", raw, 0)
        buf = bytearray(raw)
        while len(buf) < total_len:
            chunk = bytes(self.ep_in.read(min(131072, max(65536, total_len - len(buf))), timeout=self.timeout_ms))
            if not chunk:
                break
            buf.extend(chunk)
        return ctype, code, tid, bytes(buf[12:total_len])

    def cmd(
        self,
        opcode: int,
        params: tuple[int, ...] = (),
        data_out: bytes | None = None,
        allow_codes: tuple[int, ...] = (),
    ) -> tuple[int, bytes]:
        with self.lock:
            tid = self._next_tid()
            p_bytes = b"".join(struct.pack("<I", p) for p in params)
            self._send_container(PTP_TYPE_CMD, opcode, tid, p_bytes)
            if data_out is not None:
                self._send_container(PTP_TYPE_DATA, opcode, tid, data_out)

            data_in = b""
            while True:
                ctype, code, rtid, payload = self._recv_container()
                if ctype == PTP_TYPE_DATA:
                    data_in = payload
                elif ctype == PTP_TYPE_RESP:
                    if code != RC_OK and code not in allow_codes:
                        raise PtpError(f"PTP 0x{opcode:04X} failed: 0x{code:04X}", code=code)
                    return code, data_in
                else:
                    raise PtpError(f"Unexpected PTP container type {ctype} for 0x{opcode:04X}")

    def open_session(self) -> None:
        try:
            self.cmd(OC_GET_DEVICE_INFO)
        except PtpError:
            pass
        # Try Flow order first (0x9102 then 0x1002), fallback to standard order
        try:
            self.cmd(OC_OPEN_SESSION, (1,), allow_codes=(0x201E,))
        except PtpError:
            pass
        self.cmd(OC_LUMIX_OPEN_SESSION, (0x00010001,), allow_codes=(0x201E,))

    def set_liveview_hd(self) -> bool:
        """Set hidden 1280x720 liveview format ONCE before starting stream."""
        payload = struct.pack("<IIHHHH", 0x0D800011, 8, 960, 1280, 450, 30)
        try:
            self.cmd(OC_LUMIX_SET_PARAM, (0x0D800011,), data_out=payload)
            return True
        except PtpError as exc:
            print(f"[usb] HD liveview format skipped ({exc}), using default stream.")
            return False

    def start_liveview(self) -> None:
        self.cmd(OC_LUMIX_LIVEVIEW, (0x0D000010,))

    def stop_liveview(self) -> None:
        try:
            self.cmd(OC_LUMIX_LIVEVIEW, (0x0D000011,))
        except Exception:
            pass

    def get_frame(self) -> bytes | None:
        code, data = self.cmd(OC_LUMIX_GET_LIVEVIEW, (), allow_codes=(RC_NOT_READY,))
        if code == RC_NOT_READY or not data:
            return None
        soi = data.find(b"\xff\xd8")
        if soi < 0:
            return None
        return data[soi:]

    def touch_af(self, x: int, y: int, trigger: bool = True) -> None:
        x = max(0, min(1000, int(x)))
        y = max(0, min(1000, int(y)))
        start_payload = struct.pack("<IIHH", 0x030000A1, 4, x, y)
        end_payload = struct.pack("<II", 0x030000A4, 0)
        self.cmd(OC_LUMIX_TOUCH_AF, (), data_out=start_payload)
        self.cmd(OC_LUMIX_TOUCH_AF, (), data_out=end_payload)
        if trigger:
            self.cmd(OC_LUMIX_ACTION, (0x03000024,), allow_codes=(0x201D,))

    def close(self) -> None:
        self.stop_liveview()
        try:
            self.cmd(OC_CLOSE_SESSION)
        except Exception:
            pass
        try:
            usb.util.release_interface(self.dev, self._iface_num)
        except Exception:
            pass


@dataclass
class Detection:
    cls: int          # 0=fursuit_head, 1=fursuit_eye
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


class EyeLockTracker:
    """FurryKON-inspired eye lock state machine (Stage 2A + Stage 2C BH-02c):
    - Dual-threshold hysteresis: strict acquire_conf, relaxed track_conf for locked eye.
    - Strict parent-head gating: blocks orphan background eyes from hijacking AF.
    - 3-frame miss guard + grace hold with head-motion coasting.
    - 1.8x / 400ms auto-arbitrator when both eyes are visible.
    - Manual eye lock (, / .) with one-key return to auto (R).
    """

    def __init__(
        self,
        acquire_conf: float = 0.40,
        track_conf: float = 0.18,
        hold_ms: float = 450.0,
        miss_guard_frames: int = 3,
        arb_ratio: float = 1.8,
        arb_ms: float = 400.0,
        strict_head_gate: bool = True,
    ) -> None:
        self.acquire_conf = acquire_conf
        self.track_conf = track_conf
        self.hold_s = hold_ms / 1000.0
        self.miss_guard_frames = max(1, miss_guard_frames)
        self.arb_ratio = arb_ratio
        self.arb_s = arb_ms / 1000.0
        self.strict_head_gate = strict_head_gate

        self.locked_pt: tuple[float, float] | None = None
        self.locked_side: str | None = None       # "L" or "R" within active head
        self.manual_lock: bool = False            # True after user presses , / .
        self.last_eye_seen_t: float = 0.0
        self.miss_frames: int = 0
        self.last_head_center: tuple[float, float] | None = None
        self.arb_challenger_since: float | None = None
        self.arb_challenger_side: str | None = None
        self.last_event: str | None = None        # Telemetry event from latest update()
        self.last_clean_heads: list[Detection] = []
        self.last_clean_eyes: list[Detection] = []

    def set_manual(self, x: float, y: float, now: float) -> None:
        self.locked_pt = (x, y)
        self.locked_side = None
        self.manual_lock = True
        self.last_eye_seen_t = now
        self.miss_frames = 0
        self.arb_challenger_since = None

    def reset_to_auto(self) -> None:
        self.manual_lock = False
        self.arb_challenger_since = None
        self.arb_challenger_side = None

    @staticmethod
    def _eye_score(eye: Detection) -> float:
        return eye.conf * min(math.sqrt(eye.area + 1.0), 60.0)

    @staticmethod
    def _eye_in_head(eye: Detection, head: Detection) -> bool:
        hw = max(1.0, head.x2 - head.x1)
        hh = max(1.0, head.y2 - head.y1)
        ew = max(0.0, eye.x2 - eye.x1)
        eh = max(0.0, eye.y2 - eye.y1)
        if ew > hw * 0.68 or eh > hh * 0.68 or eye.area > head.area * 0.45:
            return False
        pad_x = hw * 0.12
        pad_y = hh * 0.12
        return (
            head.x1 - pad_x <= eye.cx <= head.x2 + pad_x
            and head.y1 - pad_y <= eye.cy <= head.y2 + pad_y
        )

    @staticmethod
    def _box_overlap(a: Detection, b: Detection) -> tuple[float, float]:
        xx1, yy1 = max(a.x1, b.x1), max(a.y1, b.y1)
        xx2, yy2 = min(a.x2, b.x2), min(a.y2, b.y2)
        inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
        if inter <= 0.0:
            return 0.0, 0.0
        a1, a2 = a.area, b.area
        iou = inter / (a1 + a2 - inter + 1e-6)
        iomin = inter / (min(a1, a2) + 1e-6)
        return iou, iomin

    @classmethod
    def _dedup_heads(
        cls,
        heads: list[Detection],
        iou_thr: float = 0.45,
        iomin_thr: float = 0.65,
    ) -> list[Detection]:
        ranked = sorted(heads, key=lambda h: h.conf * math.sqrt(h.area + 1.0), reverse=True)
        kept: list[Detection] = []
        for h in ranked:
            if any(
                (ov := cls._box_overlap(h, kh))[0] >= iou_thr or ov[1] >= iomin_thr
                for kh in kept
            ):
                continue
            kept.append(h)
        return sorted(kept, key=lambda h: h.cx)

    @classmethod
    def _cap_head_eyes(
        cls,
        eyes: list[Detection],
        head: Detection,
        locked_pt: tuple[float, float] | None = None,
        max_eyes: int = 2,
    ) -> list[Detection]:
        deduped: list[Detection] = []
        head_area = max(1.0, head.area)
        for e in sorted(eyes, key=lambda x: x.conf * (0.55 if x.area > head_area * 0.28 else 1.0), reverse=True):
            if any((ov := cls._box_overlap(e, ke))[0] >= 0.30 or ov[1] >= 0.65 for ke in deduped):
                continue
            deduped.append(e)
        if len(deduped) <= max_eyes:
            return sorted(deduped, key=lambda e: e.cx)

        head_h = max(1.0, head.y2 - head.y1)
        head_w = max(1.0, head.x2 - head.x1)
        lock_gate = max(28.0, min(head_w * 0.22, 110.0))

        def rank_score(e: Detection) -> float:
            rel_y = (e.cy - head.y1) / head_h
            pos_prior = 1.0 if 0.15 <= rel_y <= 0.72 else 0.65
            lock_bonus = (
                1.35
                if (locked_pt is not None and math.hypot(e.cx - locked_pt[0], e.cy - locked_pt[1]) <= lock_gate)
                else 1.0
            )
            return e.conf * pos_prior * lock_bonus

        top = sorted(deduped, key=rank_score, reverse=True)[:max_eyes]
        return sorted(top, key=lambda e: e.cx)

    def _pick_active_head(self, heads: list[Detection]) -> Detection | None:
        if not heads:
            return None
        if self.locked_pt is not None:
            containing = [
                h for h in heads
                if h.x1 <= self.locked_pt[0] <= h.x2 and h.y1 <= self.locked_pt[1] <= h.y2
            ]
            if containing:
                return min(
                    containing,
                    key=lambda h: math.hypot(h.cx - self.locked_pt[0], h.cy - self.locked_pt[1]),
                )
            return min(
                heads,
                key=lambda h: math.hypot(h.cx - self.locked_pt[0], h.cy - self.locked_pt[1]),
            )
        return max(heads, key=lambda h: h.conf * math.sqrt(h.area + 1.0))

    def _tag(self) -> str:
        side = f"[{self.locked_side}]" if self.locked_side else ""
        mode = "MAN" if self.manual_lock else "AUTO"
        return f"EYE{side} {mode}"

    def update(
        self,
        dets: list[Detection],
        now: float,
        switch_step: int = 0,
    ) -> tuple[tuple[float, float], str, Detection | None] | None:
        self.last_event = None
        # Track-level pool (relaxed threshold) vs Acquire-level pool (strict threshold)
        all_eyes = sorted((d for d in dets if d.cls == 1 and d.conf >= self.track_conf), key=lambda d: d.cx)
        strong_eyes = [e for e in all_eyes if e.conf >= self.acquire_conf]
        heads = self._dedup_heads(
            [d for d in dets if d.cls == 0 and d.conf >= self.track_conf]
        )
        strong_heads = [h for h in heads if h.conf >= self.acquire_conf]

        active_head = self._pick_active_head(heads if self.locked_pt is not None else strong_heads)

        # Coast locked_pt with head motion
        head_dx, head_dy = 0.0, 0.0
        if active_head is not None:
            if self.last_head_center is not None:
                dx = active_head.cx - self.last_head_center[0]
                dy = active_head.cy - self.last_head_center[1]
                if math.hypot(dx, dy) < max(80.0, (active_head.x2 - active_head.x1) * 0.6):
                    head_dx, head_dy = dx, dy
            self.last_head_center = (active_head.cx, active_head.cy)
        else:
            self.last_head_center = None

        head_eyes = (
            [e for e in all_eyes if self._eye_in_head(e, active_head)]
            if active_head is not None
            else []
        )
        if active_head is not None and head_eyes:
            head_eyes = self._cap_head_eyes(head_eyes, active_head, locked_pt=self.locked_pt, max_eyes=2)
        self.last_clean_heads = list(heads)
        clean_eyes_all: list[Detection] = []
        for h_item in heads:
            h_eyes = [e for e in all_eyes if self._eye_in_head(e, h_item)]
            if h_eyes:
                clean_eyes_all.extend(self._cap_head_eyes(h_eyes, h_item, locked_pt=self.locked_pt, max_eyes=2))
        self.last_clean_eyes = clean_eyes_all if self.strict_head_gate else (clean_eyes_all or all_eyes)
        strong_head_eyes = [e for e in head_eyes if e.conf >= self.acquire_conf]
        any_head_eyes = [e for e in all_eyes if any(self._eye_in_head(e, h) for h in heads)]
        any_strong_head_eyes = [
            e for e in strong_eyes if any(self._eye_in_head(e, h) for h in strong_heads)
        ]

        if self.strict_head_gate:
            # Fresh acquire / handoff ONLY accepts eyes inside a valid fursuit_head.
            strong_pool = strong_head_eyes if strong_head_eyes else any_strong_head_eyes
            # Active track prefers active_head eyes; if active_head is visible with no eye inside,
            # block orphan eyes outside it. If active_head briefly clipped out (close-up), allow
            # proximity-gated continuation inside same_eye_gate below.
            pool = head_eyes if active_head is not None else all_eyes
            switch_pool = any_head_eyes if any_head_eyes else all_eyes
        else:
            pool = head_eyes if head_eyes else all_eyes
            strong_pool = strong_head_eyes if strong_head_eyes else strong_eyes
            switch_pool = all_eyes

        # Manual switch (, / .) -> immediately promotes chosen eye to Role 1 & enables manual_lock
        if switch_step != 0 and len(switch_pool) > 1:
            ref = self.locked_pt if self.locked_pt is not None else (switch_pool[0].cx, switch_pool[0].cy)
            nearest_idx = min(
                range(len(switch_pool)),
                key=lambda i: math.hypot(switch_pool[i].cx - ref[0], switch_pool[i].cy - ref[1]),
            )
            chosen = switch_pool[(nearest_idx + switch_step) % len(switch_pool)]
            self.locked_pt = (chosen.cx, chosen.cy)
            self.manual_lock = True
            self.last_eye_seen_t = now
            self.miss_frames = 0
            self.arb_challenger_since = None
            self.last_event = "manual_switch"
            if len(head_eyes) == 2 and chosen in head_eyes:
                self.locked_side = "L" if head_eyes[0] is chosen else "R"
            else:
                self.locked_side = None
            return self.locked_pt, self._tag(), chosen

        # Active eye-lock tracking
        if self.locked_pt is not None:
            pred_x = self.locked_pt[0] + head_dx
            pred_y = self.locked_pt[1] + head_dy
            head_w = (active_head.x2 - active_head.x1) if active_head is not None else 220.0
            same_eye_gate = max(32.0, min(head_w * 0.22, 110.0))

            matched: Detection | None = None
            if pool:
                if len(head_eyes) == 2 and self.locked_side in ("L", "R"):
                    cand = head_eyes[0] if self.locked_side == "L" else head_eyes[1]
                    if math.hypot(cand.cx - pred_x, cand.cy - pred_y) <= max(same_eye_gate * 1.8, head_w * 0.45):
                        matched = cand
                if matched is None:
                    nearest = min(pool, key=lambda e: math.hypot(e.cx - pred_x, e.cy - pred_y))
                    if math.hypot(nearest.cx - pred_x, nearest.cy - pred_y) <= same_eye_gate:
                        matched = nearest

            if matched is not None:
                # 1.8x / 400ms auto-arbitrator when both eyes in the same head are visible
                if not self.manual_lock and len(head_eyes) == 2 and matched in head_eyes:
                    other = head_eyes[1] if head_eyes[0] is matched else head_eyes[0]
                    other_side = "R" if head_eyes[0] is matched else "L"
                    if other.conf >= self.acquire_conf and self._eye_score(other) >= self._eye_score(matched) * self.arb_ratio:
                        if self.arb_challenger_side != other_side or self.arb_challenger_since is None:
                            self.arb_challenger_side = other_side
                            self.arb_challenger_since = now
                        elif (now - self.arb_challenger_since) >= self.arb_s:
                            matched = other
                            self.locked_side = other_side
                            self.arb_challenger_since = None
                            self.arb_challenger_side = None
                            self.last_event = "auto_lr_switch"
                    else:
                        self.arb_challenger_since = None
                        self.arb_challenger_side = None
                else:
                    self.arb_challenger_since = None
                    self.arb_challenger_side = None

                self.locked_pt = (matched.cx, matched.cy)
                self.last_eye_seen_t = now
                self.miss_frames = 0
                if len(head_eyes) == 2 and matched in head_eyes:
                    self.locked_side = "L" if head_eyes[0] is matched else "R"
                return self.locked_pt, self._tag(), matched

            # Locked eye missing: upstream 3-frame anti-flashback guard + grace hold
            self.miss_frames += 1
            missing_s = now - self.last_eye_seen_t
            self.locked_pt = (pred_x, pred_y)
            self.arb_challenger_since = None

            if self.miss_frames <= self.miss_guard_frames:
                return self.locked_pt, "EYE[HOLD]", None

            # After 3-frame guard: smoothly hand off to another strong eye if present
            if strong_pool and (missing_s >= 0.12 or self.miss_frames > self.miss_guard_frames):
                alt = min(strong_pool, key=lambda e: math.hypot(e.cx - pred_x, e.cy - pred_y))
                self.locked_pt = (alt.cx, alt.cy)
                self.last_eye_seen_t = now
                self.miss_frames = 0
                self.manual_lock = False
                self.last_event = "miss_handoff"
                if len(head_eyes) == 2 and alt in head_eyes:
                    self.locked_side = "L" if head_eyes[0] is alt else "R"
                else:
                    self.locked_side = None
                return self.locked_pt, self._tag(), alt

            if missing_s < self.hold_s:
                return self.locked_pt, "EYE[HOLD]", None

            # Expired with no eyes -> reset to head fallback / fresh search
            self.locked_pt = None
            self.locked_side = None
            self.manual_lock = False
            self.miss_frames = 0

        # Fresh acquisition requires strict acquire_conf
        if strong_pool:
            chosen = max(strong_pool, key=self._eye_score)
            self.locked_pt = (chosen.cx, chosen.cy)
            self.last_eye_seen_t = now
            self.miss_frames = 0
            if len(head_eyes) == 2 and chosen in head_eyes:
                self.locked_side = "L" if head_eyes[0] is chosen else "R"
            else:
                self.locked_side = None
            return self.locked_pt, self._tag(), chosen

        if active_head is not None and active_head.conf >= self.acquire_conf:
            hx = active_head.cx
            hy = active_head.y1 + (active_head.y2 - active_head.y1) * 0.42
            return (hx, hy), "HEAD", active_head

        return None


class AfTelemetry:
    """Real-time AF session telemetry (eye-lock rate, drops, LR jumps, ROI hits, JSON export)."""

    def __init__(self) -> None:
        self.started_wall = datetime.now().isoformat(timespec="seconds")
        self.started_mono = time.monotonic()
        self.total_frames = 0
        self.subject_frames = 0
        self.eye_lock_frames = 0
        self.eye_hold_frames = 0
        self.head_fallback_frames = 0
        self.search_frames = 0
        self.eye_to_head_drops = 0
        self.auto_lr_switches = 0
        self.miss_handoffs = 0
        self.manual_switches = 0
        self.roi_zoom_hits = 0
        self.af_cmds_sent = 0
        self._prev_state = "SEARCH"

    @staticmethod
    def _classify_state(mode_text: str) -> str:
        if mode_text == "EYE[HOLD]":
            return "HOLD"
        if mode_text.startswith("EYE"):
            return "EYE"
        if mode_text == "HEAD":
            return "HEAD"
        return "SEARCH"

    def record(
        self,
        mode_text: str,
        used_roi: bool = False,
        event: str | None = None,
        af_sent: bool = False,
    ) -> None:
        self.total_frames += 1
        state = self._classify_state(mode_text)
        if state == "EYE":
            self.subject_frames += 1
            self.eye_lock_frames += 1
        elif state == "HOLD":
            self.subject_frames += 1
            self.eye_hold_frames += 1
        elif state == "HEAD":
            self.subject_frames += 1
            self.head_fallback_frames += 1
            if self._prev_state in ("EYE", "HOLD"):
                self.eye_to_head_drops += 1
        else:
            self.search_frames += 1
        self._prev_state = state

        if used_roi:
            self.roi_zoom_hits += 1
        if event == "auto_lr_switch":
            self.auto_lr_switches += 1
        elif event == "miss_handoff":
            self.miss_handoffs += 1
        elif event == "manual_switch":
            self.manual_switches += 1
        if af_sent:
            self.af_cmds_sent += 1

    def _rates(self, now: float) -> tuple[float, float, float, float]:
        elapsed_s = max(0.001, now - self.started_mono)
        elapsed_min = elapsed_s / 60.0
        eye_total = self.eye_lock_frames + self.eye_hold_frames
        eye_rate = (eye_total / self.subject_frames * 100.0) if self.subject_frames > 0 else 0.0
        strict_eye_rate = (self.eye_lock_frames / self.subject_frames * 100.0) if self.subject_frames > 0 else 0.0
        lr_per_min = (self.auto_lr_switches + self.miss_handoffs) / elapsed_min
        return elapsed_s, eye_rate, strict_eye_rate, lr_per_min

    def hud_line(self, now: float) -> str:
        _, eye_rate, _, lr_per_min = self._rates(now)
        return (
            f"EyeLock {eye_rate:4.1f}% | Drop->Head: {self.eye_to_head_drops} "
            f"| LR-Jump: {lr_per_min:.1f}/m | ROI: {self.roi_zoom_hits} | AF: {self.af_cmds_sent}"
        )

    def summary(self, now: float, meta: dict | None = None) -> dict:
        elapsed_s, eye_rate, strict_eye_rate, lr_per_min = self._rates(now)
        return {
            "started_at": self.started_wall,
            "duration_s": round(elapsed_s, 2),
            "avg_fps": round(self.total_frames / elapsed_s, 2),
            "total_frames": self.total_frames,
            "subject_frames": self.subject_frames,
            "eye_lock_frames": self.eye_lock_frames,
            "eye_hold_frames": self.eye_hold_frames,
            "head_fallback_frames": self.head_fallback_frames,
            "search_frames": self.search_frames,
            "eye_lock_rate_pct": round(eye_rate, 2),
            "eye_direct_rate_pct": round(strict_eye_rate, 2),
            "eye_to_head_drops": self.eye_to_head_drops,
            "auto_lr_switches": self.auto_lr_switches,
            "miss_handoffs": self.miss_handoffs,
            "manual_switches": self.manual_switches,
            "lr_switches_per_min": round(lr_per_min, 2),
            "roi_zoom_hits": self.roi_zoom_hits,
            "af_cmds_sent": self.af_cmds_sent,
            "meta": meta or {},
        }

    def save_and_print(self, now: float, out_dir: Path, meta: dict | None = None, save: bool = True) -> Path | None:
        if self.total_frames == 0:
            return None
        data = self.summary(now, meta=meta)
        print("\n================ S5M2 Fursuit AF 遥测报告 ================")
        print(f"时长: {data['duration_s']:.1f}s | 总帧数: {data['total_frames']} | 平均 FPS: {data['avg_fps']:.1f}")
        print(
            f"眼锁率(含Hold): {data['eye_lock_rate_pct']:.1f}% "
            f"(纯眼检出: {data['eye_direct_rate_pct']:.1f}%) | "
            f"有效主体帧: {data['subject_frames']} / {data['total_frames']}"
        )
        print(
            f"掉头次数(Eye->Head): {data['eye_to_head_drops']} | "
            f"自动切眼: {data['auto_lr_switches']} + 漏检交接: {data['miss_handoffs']} "
            f"({data['lr_switches_per_min']:.1f} 次/分)"
        )
        print(
            f"ROI 1.8x 命中: {data['roi_zoom_hits']} | "
            f"Touch AF 发送: {data['af_cmds_sent']} 次 | "
            f"搜索空帧: {data['search_frames']}"
        )
        saved_path: Path | None = None
        if save:
            out_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            saved_path = out_dir / f"session_{ts}.json"
            saved_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"遥测 JSON 已保存: {saved_path}")
        print("==========================================================\n")
        return saved_path


def detect_with_roi_zoom(
    model: object,
    frame: np.ndarray,
    track_conf: float,
    enable_roi_zoom: bool = True,
) -> tuple[list[Detection], bool]:
    """Run full-frame detection; if a small distant head has no eye, run a 1.8x ROI crop pass."""
    h, w = frame.shape[:2]
    res = model.predict(frame, conf=track_conf, device=0, verbose=False)[0]
    dets: list[Detection] = []
    if res.boxes is not None and len(res.boxes) > 0:
        for cls_id, conf, xyxy in zip(
            res.boxes.cls.tolist(),
            res.boxes.conf.tolist(),
            res.boxes.xyxy.tolist(),
        ):
            dets.append(Detection(int(cls_id), float(conf), *xyxy))

    if not enable_roi_zoom:
        return dets, False

    eyes = [d for d in dets if d.cls == 1]
    heads = [d for d in dets if d.cls == 0]
    if eyes or not heads:
        return dets, False

    # Close-up guard (FurryKON Stage 2B-2): zoom distant/mid heads (< 45% frame width) when eyes drop out
    target_head = max(heads, key=lambda d: d.conf * math.sqrt(d.area + 1.0))
    head_w = target_head.x2 - target_head.x1
    if head_w >= w * 0.45 or head_w < 16:
        return dets, False

    # Crop a 1.8x zoomed window centered on the head
    roi_w = max(int(w / 1.8), int(head_w * 2.2))
    roi_h = max(int(h / 1.8), int((target_head.y2 - target_head.y1) * 2.2))
    cx, cy = int(target_head.cx), int(target_head.cy)
    x1 = max(0, min(w - roi_w, cx - roi_w // 2))
    y1 = max(0, min(h - roi_h, cy - roi_h // 2))
    x2 = min(w, x1 + roi_w)
    y2 = min(h, y1 + roi_h)
    if (x2 - x1) < 64 or (y2 - y1) < 64:
        return dets, False

    crop = frame[y1:y2, x1:x2]
    res_roi = model.predict(crop, conf=track_conf, device=0, verbose=False)[0]
    used_roi = False
    if res_roi.boxes is not None and len(res_roi.boxes) > 0:
        for cls_id, conf, xyxy in zip(
            res_roi.boxes.cls.tolist(),
            res_roi.boxes.conf.tolist(),
            res_roi.boxes.xyxy.tolist(),
        ):
            if int(cls_id) == 1:
                dets.append(
                    Detection(1, float(conf), xyxy[0] + x1, xyxy[1] + y1, xyxy[2] + x1, xyxy[3] + y1)
                )
                used_roi = True
    return dets, used_roi


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", type=lambda s: int(s, 0), default=None, help="Optional USB PID e.g. 0x2382 or 0x2384")
    parser.add_argument("--probe", action="store_true", help="Only test USB connection & session handshake")
    parser.add_argument("--hd", action="store_true", help="Request hidden 1280x720 liveview format once")
    parser.add_argument("--weights", default=str(ROOT / "weights" / "fursuit_best.pt"))
    parser.add_argument("--conf-acquire", type=float, default=0.40, help="Strict threshold for new target acquisition")
    parser.add_argument("--conf-track", type=float, default=0.15, help="Relaxed threshold to keep tracking locked eye")
    parser.add_argument("--hz", type=float, default=5.0, help="Max Touch AF rate (Hz)")
    parser.add_argument("--deadzone", type=float, default=20.0, help="Min delta (0-1000) to resend")
    parser.add_argument("--smooth", type=float, default=0.45, help="EMA smoothing factor (0-1)")
    parser.add_argument("--eye-hold-ms", type=float, default=800.0, help="Grace hold before degrading from eye to head (ms)")
    parser.add_argument("--miss-guard", type=int, default=3, help="Frames to reject opposite eye on brief dropout")
    parser.add_argument("--arb-ratio", type=float, default=1.8, help="Score ratio required for auto eye switch")
    parser.add_argument("--arb-ms", type=float, default=400.0, help="Sustained duration required for auto eye switch (ms)")
    parser.add_argument("--no-roi-zoom", action="store_true", help="Disable 1.8x distant-eye ROI zoom pass")
    parser.add_argument("--no-strict-head-gate", action="store_true", help="Allow orphan eyes outside any fursuit_head")
    parser.add_argument("--no-telemetry-save", action="store_true", help="Do not save session telemetry JSON on exit")
    args = parser.parse_args()

    cam = LumixUsbPtp(pid=args.pid)
    print(f"[usb] Connected: VID=0x{cam.vid:04X} PID=0x{cam.pid:04X}")
    cam.open_session()
    print("[usb] PTP + Lumix session opened OK!")

    if args.probe:
        cam.close()
        return

    from ultralytics import YOLO

    weights_path = Path(args.weights)
    if not weights_path.exists():
        cam.close()
        raise SystemExit(f"Weights not found: {weights_path}")

    model = YOLO(str(weights_path))
    if args.hd:
        cam.set_liveview_hd()
    cam.start_liveview()

    auto_af = True
    strict_head_gate = not args.no_strict_head_gate
    tracker = EyeLockTracker(
        acquire_conf=args.conf_acquire,
        track_conf=args.conf_track,
        hold_ms=args.eye_hold_ms,
        miss_guard_frames=args.miss_guard,
        arb_ratio=args.arb_ratio,
        arb_ms=args.arb_ms,
        strict_head_gate=strict_head_gate,
    )
    telemetry = AfTelemetry()
    smoothed_pt: tuple[float, float] | None = None
    pending_switch = 0
    manual_pt: tuple[int, int] | None = None
    last_af_time = 0.0
    last_af_xy: tuple[int, int] | None = None
    min_interval = 1.0 / max(0.5, args.hz)

    win = "S5M2 USB Fursuit AF (Space=Pause, ,/.=Switch Eye, R=Auto, Click=Manual, Q=Quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def on_mouse(event: int, mx: int, my: int, flags: int, param: object) -> None:
        nonlocal manual_pt
        if event == cv2.EVENT_LBUTTONDOWN:
            manual_pt = (mx, my)

    cv2.setMouseCallback(win, on_mouse)

    t0 = time.monotonic()
    frames = 0
    fps = 0.0

    try:
        while True:
            jpg = cam.get_frame()
            if jpg is None:
                time.sleep(0.005)
                continue

            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue

            frames += 1
            now = time.monotonic()
            if now - t0 >= 1.0:
                fps = frames / (now - t0)
                frames = 0
                t0 = now

            h, w = frame.shape[:2]

            if manual_pt is not None:
                mx, my = manual_pt
                manual_pt = None
                tx = int(round(mx * 1000.0 / w))
                ty = int(round(my * 1000.0 / h))
                try:
                    cam.touch_af(tx, ty, trigger=True)
                    last_af_time = now
                    last_af_xy = (tx, ty)
                except PtpError as exc:
                    print(f"[af] manual error: {exc}")
                tracker.set_manual(float(mx), float(my), now)
                smoothed_pt = (float(mx), float(my))

            dets, used_roi = detect_with_roi_zoom(
                model, frame, track_conf=args.conf_track, enable_roi_zoom=not args.no_roi_zoom
            )

            sel = tracker.update(dets, now, switch_step=pending_switch)
            pending_switch = 0
            active_det = sel[2] if sel is not None else None
            draw_dets = list(tracker.last_clean_heads) + list(tracker.last_clean_eyes)
            if active_det is not None and active_det not in draw_dets:
                draw_dets.append(active_det)

            for d in draw_dets:
                if d is active_det:
                    color = (0, 120, 255)
                    thick = 3
                elif d.conf < args.conf_acquire:
                    color = (120, 120, 120)
                    thick = 1
                else:
                    color = (80, 210, 90) if d.cls == 0 else (210, 200, 50)
                    thick = 2
                label = f"{'HEAD' if d.cls == 0 else 'EYE'} {d.conf:.2f}"
                cv2.rectangle(frame, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), color, thick)
                cv2.putText(frame, label, (int(d.x1), max(16, int(d.y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

            mode_text = "SEARCH"
            af_sent = False
            if sel is not None:
                (tx_px, ty_px), mode_text, _ = sel
                if smoothed_pt is None or (mode_text.startswith("EYE") and math.hypot(tx_px - smoothed_pt[0], ty_px - smoothed_pt[1]) > 140):
                    smoothed_pt = (tx_px, ty_px)
                else:
                    a = args.smooth
                    smoothed_pt = (a * tx_px + (1 - a) * smoothed_pt[0],
                                   a * ty_px + (1 - a) * smoothed_pt[1])

                sx, sy = smoothed_pt
                cv2.drawMarker(frame, (int(sx), int(sy)), (0, 80, 255),
                               cv2.MARKER_CROSS, 20, 2)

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

            telemetry.record(mode_text=mode_text, used_roi=used_roi, event=tracker.last_event, af_sent=af_sent)

            roi_tag = " | ROIx1.8" if used_roi else ""
            gate_tag = " | Gate:HEAD" if strict_head_gate else ""
            hud = f"USB AF: {'ON' if auto_af else 'PAUSED'} | {mode_text}{roi_tag}{gate_tag} | {w}x{h} {fps:.1f} fps"
            cv2.putText(frame, hud, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 255, 160) if auto_af else (0, 160, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, telemetry.hud_line(now), (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (220, 240, 255), 1, cv2.LINE_AA)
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
                "script": "fursuit_af_usb.py",
                "weights": str(weights_path.name),
                "hd": bool(args.hd),
                "strict_head_gate": strict_head_gate,
                "conf_acquire": args.conf_acquire,
                "conf_track": args.conf_track,
            },
            save=not args.no_telemetry_save,
        )
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
