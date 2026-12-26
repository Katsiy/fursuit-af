"""Inspect & audit Vivante NBG (VPMN v1.x: 0x0001000E / 0x0001000F / 0x00010014).

Verifies S5M2 / S5M2X VIPNano-DI (hw_target=0x84) hardware budgets and I/O contracts
against lumix-s5m2x-research docs 167 / 171 / 470 / 472 / 475.
"""

from collections import Counter
from pathlib import Path
import struct
import sys
from typing import Dict, List, Optional, Tuple

VPMN_MAX_BYTES = 1_441_792      # 0x160000 flash slot
SAFE_POOL_BYTES = 677_376       # 1st-3rd, 5th-7th stock pool size (4th = 815,488)
MAX_POOL_BYTES_4TH = 815_488
VIP_SRAM_BYTES = 131_072        # 128 KiB
CAMERA_COEF_MAX = 1_042_560     # 3rd slot stock coef blocks total
CAMERA_VERSION_MAX = 0x00010014
EXPECTED_HW_TARGET = 0x84
EXPECTED_PREPROC = "com.vivantecorp.extension.evis.pre_process_nv12_copy_U8toU8"

SECTION_NAMES = [
    "input_table",
    "output_table",
    "layer_table",
    "operation_table",
    "LCD_table",
    "LCD",
    "nn_op_data_table",
    "tp_op_data_table",
    "sh_op_data_table",
    "patch_data_table",
    "layer_param_table",
    "sw_op_data_table",
    "hw_init_op_table",
    "ICD_table",
    "ICD",
    "ppu_param_table",
]

DATA_FORMAT_NAMES = {
    0: "FP32",
    1: "FP16",
    2: "UINT8",
    3: "INT8",
    4: "UINT16",
    5: "INT16",
}

QUAN_FORMAT_NAMES = {
    0: "NONE",
    1: "DFP",
    2: "AFFINE_ASYMM",
}


def _check_stride(total_size: int, candidates: Tuple[int, ...]) -> Optional[int]:
    if total_size == 0:
        return None
    for s in candidates:
        if total_size % s == 0:
            return s
    return None


def _parse_inout_entries(data: bytes, off: int, sz: int, count: int) -> List[dict]:
    entries = []
    if count <= 0 or sz < count * 116:
        return entries
    stride = sz // count
    for i in range(count):
        base = off + i * stride
        dim_count = struct.unpack_from("<I", data, base)[0]
        dims = list(struct.unpack_from("<6I", data, base + 4))
        df, dt, qf, fp, scale, zp = struct.unpack_from("<IIIifi", data, base + 0x1C)
        name = data[base + 0x34:base + 0x74].split(b"\x00", 1)[0].decode("ascii", "replace")
        entries.append(
            {
                "index": i,
                "dim_count": dim_count,
                "dims": dims,
                "data_format": df,
                "data_type": dt,
                "quan_format": qf,
                "fixed_pos": fp,
                "tf_scale": scale,
                "tf_zerop": zp,
                "name": name,
                "stride": stride,
            }
        )
    return entries


def _detect_version_strides(data: bytes, version: int, op_count: int, sections: Dict[str, Tuple[int, int]]) -> Dict[str, str]:
    op_off, op_sz = sections["operation_table"]
    tp_off, tp_sz = sections["tp_op_data_table"]
    nn_off, nn_sz = sections["nn_op_data_table"]
    pt_off, pt_sz = sections["patch_data_table"]

    info: Dict[str, str] = {}
    if op_count > 0 and op_sz % op_count == 0:
        op_stride = op_sz // op_count
    else:
        op_stride = 28 if version >= 0x00010014 else 24
    info["op_table_stride"] = f"{op_stride} B"

    max_idx: Dict[int, int] = {}
    if op_count > 0 and op_stride in (24, 28) and op_off + op_count * op_stride <= len(data):
        for i in range(op_count):
            t, idx = struct.unpack_from("<II", data, op_off + i * op_stride)
            if t != 65535:
                max_idx[t] = max(max_idx.get(t, -1), idx)

    # TP op stride: 128 B in 0x0001000F, 192 B in 0x00010014
    tp_max = max_idx.get(3, -1)
    if tp_sz > 0 and tp_max >= 0:
        if tp_sz % 128 == 0 and (tp_sz // 128) >= (tp_max + 1) and (tp_sz % 192 != 0 or (tp_sz // 192) < (tp_max + 1)):
            tp_stride = 128
        elif tp_sz % 192 == 0 and (tp_sz // 192) >= (tp_max + 1):
            tp_stride = 192
        else:
            tp_stride = _check_stride(tp_sz, (192, 128)) or 0
    else:
        tp_stride = 192 if version >= 0x00010014 else 128
    tp_slots = (tp_sz // tp_stride) if tp_stride else 0
    info["tp_op"] = f"{tp_stride} B/entry ({tp_slots} slots, max_idx={tp_max})"

    # NN op stride: 128 B when feature_db nn_command_size bits == 0
    nn_max = max_idx.get(2, -1)
    nn_slots = nn_sz // 128
    nn_nz = sum(1 for i in range(nn_slots) if any(data[nn_off + i * 128:nn_off + (i + 1) * 128])) if nn_slots else 0
    info["nn_op"] = f"128 B/entry ({nn_nz}/{nn_slots} non-zero, max_idx={nn_max})"

    # Patch entry stride: 28 B in 0x0001000E/0x0001000F, 20 B in 0x00010014
    pt_stride = 20 if (pt_sz % 20 == 0 and pt_sz % 28 != 0) else (28 if pt_sz % 28 == 0 else _check_stride(pt_sz, (20, 28)) or 0)
    pt_slots = (pt_sz // pt_stride) if pt_stride else 0
    info["patch_table"] = f"{pt_stride} B/entry ({pt_slots} slots)"
    return info


def inspect_nbg(nb_path: Path) -> int:
    data = nb_path.read_bytes()
    size = len(data)
    fails = 0
    warns = 0

    def status(label: str, level: str, detail: str) -> None:
        nonlocal fails, warns
        if level == "FAIL":
            fails += 1
        elif level == "WARN":
            warns += 1
        print(f"  [{level:4s}] {label:<26s}: {detail}")

    magic = data[:4]
    version, hw_target = struct.unpack_from("<II", data, 4)
    name_raw = data[0x0C:0x4C].split(b"\x00", 1)[0].decode("ascii", "replace")
    layer_count, op_count, input_count, output_count = struct.unpack_from("<IIII", data, 0x4C)
    feature_db, num_pixel_pipes = struct.unpack_from("<II", data, 0x5C)
    core_count, r1, r2, r3 = struct.unpack_from("<BBBB", data, 0x64)
    vsi_res0 = struct.unpack_from("<I", data, 0x68)[0]
    pool_size, pool_align, pool_base = struct.unpack_from("<III", data, 0x15C)
    axi_base, axi_size, vip_base, vip_size = struct.unpack_from("<IIII", data, 0x168)

    sections: Dict[str, Tuple[int, int]] = {}
    for i, sname in enumerate(SECTION_NAMES):
        sections[sname] = struct.unpack_from("<II", data, 0x178 + i * 8)

    print(f"File       : {nb_path}")
    print(f"Total Size : {size:,} B ({size / 1024:.1f} KB / {size / 1024 / 1024:.3f} MB)")
    print(f"Name       : {name_raw}")
    print(f"Graph      : layers={layer_count} ops={op_count} inputs={input_count} outputs={output_count}")
    print(
        f"Flags      : feature_db=0x{feature_db:X} num_pixel_pipes={num_pixel_pipes} "
        f"core_count={core_count} r1..3=({r1},{r2},{r3}) vsi_reserved[0]=0x{vsi_res0:X}"
    )
    print(
        f"Memory     : pool={pool_size:,} B (align={pool_align}) | "
        f"axi_sram={axi_size:,} B | vip_sram={vip_size:,} B"
    )

    # Section table summary
    print("\nSection Table (0x178..0x1F8):")
    max_end = 0
    for sname in SECTION_NAMES:
        off, sz = sections[sname]
        end = off + sz
        if end > max_end:
            max_end = end
        print(f"  {sname:<20s}: off=0x{off:06X} ({off:9,d})  size=0x{sz:06X} ({sz:9,d})  end=0x{end:06X}")
    hdr_tail = struct.unpack_from("<4I", data, 0x1F8)
    print(f"  header@0x1F8..0x208 : {tuple(f'0x{v:X}' for v in hdr_tail)}")

    # Version-aware table strides
    strides = _detect_version_strides(data, version, op_count, sections)
    print("\nTable Strides (version-detected):")
    for k, v in strides.items():
        print(f"  {k:<20s}: {v}")

    # True LCD coefficient vs state breakdown
    lt_off, lt_sz = sections["LCD_table"]
    lcd_off, lcd_sz = sections["LCD"]
    coef_blocks = coef_bytes = coef_payload = 0
    state_blocks = state_bytes = empty_entries = 0
    for i in range(lt_sz // 8):
        boff, bsz = struct.unpack_from("<II", data, lt_off + i * 8)
        if bsz == 0:
            empty_entries += 1
            continue
        if bsz >= 64 and lcd_off + boff + 16 <= size:
            ps = struct.unpack_from("<4I", data, lcd_off + boff)
            if 64 + sum(ps) == bsz and all(x % 64 == 0 for x in ps) and sum(ps) > 0:
                coef_blocks += 1
                coef_bytes += bsz
                coef_payload += bsz - 64
                continue
        state_blocks += 1
        state_bytes += bsz

    print("\nLCD Breakdown (0x1A0 is LCD offset/size, NOT pure coef size):")
    print(f"  LCD.offset          : {lcd_off:,} B (0x{lcd_off:X}) [header + tables + op cmds + patch + ICD]")
    print(f"  LCD.size            : {lcd_sz:,} B ({lcd_sz / 1024:.1f} KB)")
    print(f"  coef_blocks         : {coef_blocks} blocks, {coef_bytes:,} B ({coef_bytes / 1024:.1f} KB, payload {coef_payload:,} B)")
    print(f"  state/other blocks  : {state_blocks} blocks, {state_bytes:,} B ({state_bytes / 1024:.1f} KB) | empty slots={empty_entries}")

    # Input / Output tables
    in_off, in_sz = sections["input_table"]
    out_off, out_sz = sections["output_table"]
    inputs = _parse_inout_entries(data, in_off, in_sz, input_count)
    outputs = _parse_inout_entries(data, out_off, out_sz, output_count)

    print("\nInputs:")
    for e in inputs:
        df_s = DATA_FORMAT_NAMES.get(e["data_format"], str(e["data_format"]))
        qf_s = QUAN_FORMAT_NAMES.get(e["quan_format"], str(e["quan_format"]))
        print(
            f"  in[{e['index']}] {e['name']!r}: dc={e['dim_count']} dims={e['dims'][:4]} "
            f"fmt={df_s} quan={qf_s} fp={e['fixed_pos']} scale={e['tf_scale']} zp={e['tf_zerop']}"
        )

    print("\nOutputs:")
    for e in outputs:
        df_s = DATA_FORMAT_NAMES.get(e["data_format"], str(e["data_format"]))
        qf_s = QUAN_FORMAT_NAMES.get(e["quan_format"], str(e["quan_format"]))
        dq_min = (0 - e["tf_zerop"]) * e["tf_scale"]
        dq_max = (255 - e["tf_zerop"]) * e["tf_scale"]
        print(
            f"  out[{e['index']}] {e['name']!r}: dc={e['dim_count']} dims={e['dims'][:4]} "
            f"fmt={df_s} quan={qf_s} fp={e['fixed_pos']} scale={e['tf_scale']:.8f} zp={e['tf_zerop']} "
            f"dequant=[{dq_min:.3f}, {dq_max:.3f}]"
        )

    # Layer table summary
    l_off, l_sz = sections["layer_table"]
    layer0_name = ""
    layer_hist = Counter()
    if layer_count > 0 and l_sz == layer_count * 76:
        for i in range(layer_count):
            nm = data[l_off + i * 76:l_off + i * 76 + 64].split(b"\x00", 1)[0].decode("ascii", "replace")
            if i == 0:
                layer0_name = nm
            layer_hist[nm] += 1
        print(f"\nLayer[0]: {layer0_name}")
        print(f"Layer histogram: {dict(layer_hist)}")

    # Readiness Checklist
    print("\n=== S5M2 VIPNano-DI Readiness Checklist ===")
    status("magic", "PASS" if magic == b"VPMN" else "FAIL", f"{magic!r}")
    if version > CAMERA_VERSION_MAX:
        status("version", "FAIL", f"0x{version:08X} > 0x{CAMERA_VERSION_MAX:08X} (rejected by camera loader)")
    elif version == CAMERA_VERSION_MAX:
        status("version", "PASS", f"0x{version:08X} (exact camera match)")
    else:
        status("version", "WARN", f"0x{version:08X} <= 0x{CAMERA_VERSION_MAX:08X} (passes gate; verify legacy layout at runtime)")
    status("hw_target", "PASS" if hw_target == EXPECTED_HW_TARGET else "FAIL", f"0x{hw_target:08X} (expect 0x84)")
    status(
        "file_integrity",
        "PASS" if max_end <= size else "FAIL",
        f"max_section_end=0x{max_end:X} vs file_size=0x{size:X} (diff={size - max_end:,} B)",
    )
    status(
        "total_vpmn_size",
        "PASS" if size <= VPMN_MAX_BYTES else "FAIL",
        f"{size:,} B vs {VPMN_MAX_BYTES:,} B (margin={VPMN_MAX_BYTES - size:+,} B)",
    )
    if pool_size <= SAFE_POOL_BYTES:
        status("pool_size", "PASS", f"{pool_size:,} B vs {SAFE_POOL_BYTES:,} B (margin={SAFE_POOL_BYTES - pool_size:+,} B)")
    elif pool_size <= MAX_POOL_BYTES_4TH:
        status("pool_size", "WARN", f"{pool_size:,} B > {SAFE_POOL_BYTES:,} B (fits 4th slot 815,488 B only)")
    else:
        status("pool_size", "FAIL", f"{pool_size:,} B > {MAX_POOL_BYTES_4TH:,} B")
    status("vip_sram", "PASS" if vip_size <= VIP_SRAM_BYTES else "FAIL", f"{vip_size:,} B vs {VIP_SRAM_BYTES:,} B")
    status(
        "coef_blocks_ref",
        "PASS" if coef_bytes <= CAMERA_COEF_MAX else "WARN",
        f"{coef_bytes:,} B vs stock max {CAMERA_COEF_MAX:,} B ({coef_bytes - CAMERA_COEF_MAX:+,} B)",
    )

    if len(inputs) == 2:
        in0_ok = inputs[0]["dims"][:4] == [320, 256, 1, 1] and inputs[0]["data_format"] == 2
        in1_ok = inputs[1]["dims"][:4] == [320, 128, 1, 1] and inputs[1]["data_format"] == 2
        q_ok = inputs[0]["quan_format"] == 0 and inputs[1]["quan_format"] == 0
        status(
            "nv12_dual_inputs",
            "PASS" if (in0_ok and in1_ok and q_ok) else "WARN",
            f"in0={inputs[0]['dims'][:4]}/qf={inputs[0]['quan_format']} in1={inputs[1]['dims'][:4]}/qf={inputs[1]['quan_format']}",
        )
    else:
        status("nv12_dual_inputs", "FAIL", f"input_count={input_count} (camera expects 2: Y 320x256 + UV 320x128)")

    status(
        "nv12_preproc_layer0",
        "PASS" if layer0_name == EXPECTED_PREPROC else "FAIL",
        f"{layer0_name!r}",
    )

    if len(outputs) == 1:
        o = outputs[0]
        if o["dim_count"] == 3 and o["dims"][:3] == [7, 1680, 1]:
            status("output_shape", "PASS", f"dims={o['dims'][:3]} (matches N=7, 1680 anchors)")
        elif o["dim_count"] == 3 and o["dims"][:3] == [1680, 7, 1]:
            status("output_shape", "FAIL", f"dims={o['dims'][:3]} is TRANSPOSED! Export ONNX as [1, 1680, 7]")
        else:
            status("output_shape", "FAIL", f"dims={o['dims'][:4]} (expected [7, 1680, 1])")

        dq_min = (0 - o["tf_zerop"]) * o["tf_scale"]
        dq_max = (255 - o["tf_zerop"]) * o["tf_scale"]
        in_cam_range = (0.015 <= o["tf_scale"] <= 0.030) and (50 <= o["tf_zerop"] <= 140)
        status(
            "output_quant_range",
            "PASS" if in_cam_range else "WARN",
            f"scale={o['tf_scale']:.6f} zp={o['tf_zerop']} dequant=[{dq_min:.2f}, {dq_max:.2f}] "
            f"(camera refs: scale=0.018..0.025, zp=63..125, range~[-2.8, +4.9])",
        )
    else:
        status("output_shape", "FAIL", f"output_count={output_count} (expected 1)")

    print(f"\nSummary: {fails} FAIL, {warns} WARN")
    return 1 if fails else 0


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("nbg_out_nbg_viplite/network_binary.nb")
    raise SystemExit(inspect_nbg(target))
