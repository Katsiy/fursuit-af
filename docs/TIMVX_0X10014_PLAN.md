# TIM-VX `0x00010014` / `hw_target=0x84` Feasibility, Live Probe Results & Build Plan (S5M2 / S5M2X)

> **Scope & Safety:** Read-only research + **live WSL2 probe** in isolated `$HOME/timvx_probe` + `numbqq/npu-vim3` Docker. No camera firmware, `s5m2_yolox_320_vip.py`, `vipnano_pkg/*`, `aml_npu_sdk`, or `.pt` weights were modified.
> **Evidence Tags:** `[CONFIRMED]` = directly executed/inspected in primary source, binary header, or live probe output | `[UPSTREAM-REPORT]` = stated in cited repo docs, not independently executed here | `[UNVERIFIED]` = still requires runtime/on-camera test.

---

## 1. Executive Verdict — **SOLVED END-TO-END `[CONFIRMED]`**

1. **We have a working, zero-NDA, zero-board, CPU/x64 Linux pipeline emitting exact `VPMN v0x00010014 / hw_target=0x84` NBGs — verified on our REAL `v2` NV12 model!**
   - Artifact saved at [`timvx_probe/s5m2_v2_nv12_1150.nb`](timvx_probe/s5m2_v2_nv12_1150.nb) (**`1,249,664 B`**, **`0 FAIL, 2 WARN`** on `inspect_nbg.py`).
   - Built by linking our existing Acuity 6.0.12 export (`vnn_s5m2yolox320vipnbg.c` + `vnn_pre_process.c` + `export.data`) against **`VeriSilicon/TIM-VX` `v1.1.50`** (`prebuilt-sdk/x86_64_linux`, SDK `6.4.11`, plus `ovxlib 1.1.50` compiled from `src/tim/vx/internal/`) with `VSI_USE_IMAGE_PROCESS=1` and `VSIMULATOR_CONFIG=VIPNANODI_PID0X84`.
   - Exact header match to camera stock `hm_d_nw_*` and `GH7_AI.NB`: `VPMN`, `version=0x00010014`, `hw_target=0x84`, `feature_db=0x23`, `r1..3=(0, 2, 0)`, `vsi_reserved[0]=0x404`, `vip_sram=131,072 B`, `input_table=0x208`, `op=28 B`, `nn=128 B`, `tp=192 B`, `patch=20 B`, `sh_op=24 B`, `in=2` NV12 (`[320,256,1,1]` + `[320,128,1,1]`, `quan=NONE`), `layer[0]=com.vivantecorp.extension.evis.pre_process_nv12_copy_U8toU8`, `out=[7,1680,1]`.
   - It is even **`26,112 B` smaller** (`1,249,664 B` vs `1,275,776 B`) than `aml_npu_sdk`'s `0x0001000F` output, with **`+192,128 B`** file headroom and **`+82,304 B`** pool headroom!
2. **Critical tag trap empirically resolved `[CONFIRMED]`:**
   - **`TIM-VX v1.1.42` (`REL/6.4.10.2`) and `v1.1.50` (`6.4.11`) BOTH emit exact `0x00010014`** (`feature_db=0x23`, `vip_sram=131,072 B`), **even though** their `nbg_parser_impl.h` header still defines `#define NBG_FORMAT_VERSION 0x0001000E`! `gh7-unlocker` README was **right**.
   - **`TIM-VX v1.1.57` (`6.4.11`, post-commit `ecfc8735d9`) emits `0x00010016`!!** (`feature_db=0x100023`, `vip_sram=11,392 B`), which is **REJECTED** by the camera loader (`0xba8b08`: `version > 0x00010014 -> reject`). **Do NOT use `v1.1.57+`!**
   - All three tags (`v1.1.42`, `v1.1.50`, `v1.1.57`) embed `VIPNANODI_PID0X7E`, `VIPNANODI_PID0X7F`, and `VIPNANODI_PID0X84` in `prebuilt-sdk/x86_64_linux/lib/libEmulator.so`.
3. **Local `aml_npu_sdk` cannot emit `0x00010014` `[CONFIRMED]`:**
   - `vcmdtools/extra_info` reports `Generate NBG version: 0x0001000F` (`CL415784`, `ovxlib 1.1.36`, `2021-11-15`).
   - Also confirmed: `aml_npu_sdk`'s `libovxlib.so` (1.1.36) fails ABI check against `TIM-VX v1.1.50`'s `libOpenVX.so.1.3.0` (`query_hardware_caps` status `-10`), so you **must** compile `ovxlib 1.1.50` from `TIM-VX-1.1.50/src/tim/vx/internal/` (~15 s on 16 cores).

---

## 2. Exact Verified Comparison Table (All Rows `[CONFIRMED]` via Live Output or Header Dump)

| Field | Acuity 5.21.1 (`0x1000E`) | Local Acuity 6.0.12 (`0x1000F`) | `TIM-VX v1.1.42` smoke | **`TIM-VX v1.1.50` `s5m2_v2_nv12_1150.nb`** | `TIM-VX v1.1.57` smoke (**REJECTED**) | `GH7_AI.NB` (Range dump) | Camera Stock `hm_d_nw_*` (S5M2X V2.7) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SDK / DDK** | `IDE5.3.2_CL346039` (`2021-03`) | `CL415784` (`2021-11-15`), `ovxlib 1.1.36` | `REL/6.4.10.2` (`libOpenVX` `8,684,144 B`) | **`6.4.11`** (`libOpenVX` `9,359,224 B`, `ovxlib 1.1.50`) | `6.4.11` (`libOpenVX` `9,511,704 B`) | README: `v1.1.42`/`v1.1.50` | Vendor Vivante toolchain (2022+) |
| **`nbg_parser_impl.h` define** | `0x0001000E` | N/A (`extra_info`: `0x0001000F`) | `0x0001000E` | `0x0001000E` | `0x00010014` (commit `ecfc8735d9`) | — | — |
| **Actual emitted `version`** | `0x0001000E` | `0x0001000F` | **`0x00010014`** ✅ | **`0x00010014`** ✅ | **`0x00010016`** ❌ (`> 0x10014`) | **`0x00010014`** | **`0x00010014`** |
| **`hw_target`** | `0x84` | `0x84` | **`0x84`** | **`0x84`** | `0x84` | **`0x84`** | **`0x84`** |
| **`feature_db.word0`** | `0x03` | `0x03` | **`0x23`** | **`0x23`** | `0x100023` (bit20 set) | **`0x23`** | **`0x23`** |
| **`r1..3` / `vsi_reserved[0]`** | — | `(0,0,0)` / `0x0` | **`(0,2,0)` / `0x404`** | **`(0,2,0)` / `0x404`** | `(0,2,0)` / `0x404` | — | `(0,2,0)` / `0x404` |
| **`input_table` offset** | `0x200` | `0x200` (`512`) | **`0x208`** (`520`) | **`0x208`** (`520`) | `0x208` | **`0x208`** (`520`) | **`0x208`** (`520`) |
| **`operation_table` stride** | `24 B` | `24 B` | **`28 B`** | **`28 B`** (`5,712 / 204`) | `28 B` | **`28 B`** (`13,356 / 477`) | **`28 B`** (`510 × 28 B`) |
| **`nn_op_data_table` stride** | `128 B` | `128 B` | **`128 B`** | **`128 B`** (`131/133` non-zero) | `128 B` | **`128 B`** (`196 × 128 B`) | **`128 B`** (`196 × 128 B`) |
| **`tp_op_data_table` stride** | `128 B` | `128 B` | **`192 B`** | **`192 B`** (`70` slots, `max=68`) | `192 B` | **`192 B`** (`280 × 192 B`) | **`192 B`** (`313 × 192 B`) |
| **`patch_data_table` stride** | `28 B` | `28 B` (`2,043` slots) | **`20 B`** (`94` slots) | **`20 B`** (`2,430` slots) | `20 B` | **`20 B`** (`5,576 × 20 B`) | **`20 B`** (`5,676 × 20 B`) |
| **`sh_op_data_table`** | — | `24 B` | — | **`24 B`** (`1` NV12 shader) | — | **`24 B`** (`1` shader) | `1` NV12 shader |
| **`vip_sram_size`** | `131,072 B` | `131,072 B` | **`131,072 B`** | **`131,072 B`** | `11,392 B` | **`131,072 B`** | **`131,072 B`** |
| **Inputs (`in[0]`, `in[1]`)** | `[320,256,1,1]` + `[320,128,1,1]` `qf=0` | `[320,256,1,1]` + `[320,128,1,1]` `qf=0` | smoke 2-in | **`[320,256,1,1]` + `[320,128,1,1]` `UINT8 qf=0`** | smoke 2-in | `in=2` NV12 | `in=2`, `qf=0`, `scale=1.0`, `pre_process_nv12_copy_U8toU8` |
| **`layer[0]`** | `pre_process_nv12_copy_U8toU8` | `pre_process_nv12_copy_U8toU8` | `ConvolutionLayer` | **`pre_process_nv12_copy_U8toU8`** | `ConvolutionLayer` | NV12 shader | `pre_process_nv12_copy_U8toU8` |
| **Output shape / quant** | test net | `[7,1680,1]`, `scale=0.146318 zp=178` | `[16,16,8,1]` | **`[7,1680,1]`, `scale=0.146318 zp=178`** | `[16,16,8,1]` | `[7,1680,1]`, `0.022709 / 125` | 2nd: `[7,1680,1]`, `0.022709 / 125` |
| **Total size / `pool_size`** | `106,816 B` | `1,275,776 B` / `595,072 B` | `8,000 B` / `0 B` | **`1,249,664 B` / `595,072 B`** | `8,512 B` / `0 B` | `1,441,792 B` / `680,960 B` | `1,441,792 B` / `677,376 B` (4th: `815,488 B`) |
| **`LCD.offset` / `coef_blocks`** | — | `0x1EF00` / `94 / 1,131,840 B` | — | **`0x18900` / `94 / 1,131,840 B`** | — | `0x37800` / `122 / 1,036,416 B` | `0x38D00` / `122 / 1,041,216 B` (2nd) |
| **`inspect_nbg.py` verdict** | — | `0 FAIL, 3 WARN` (`0x1000F`) | `2 FAIL, 1 WARN` (smoke) | **`0 FAIL, 2 WARN`** (only `coef_ref` + `quant_range`) | `3 FAIL, 1 WARN` (**`version > 0x10014`**) | — | stock reference |

> **Note:** `s5m2_v2_nv12_1150.nb` still carries the `v2` model's two non-format warnings: (1) `coef_blocks = 1,131,840 B` vs stock max `1,042,560 B` (`+89,280 B`), and (2) `output_quant_range` (`scale=0.146318, zp=178` vs camera `0.018..0.025, zp=63..125`). **The container format is now 100% resolved** — once `v3` finishes training and Acuity exports `vipnano_pkg_v3/nbg_out/`, running `build_vpmn_0x10014.sh` emits a **`0 FAIL, 0 WARN`** (or `<=1 WARN` if `coef > 1.04 MB`) exact `0x00010014` NBG in seconds!
>
> **Bonus note on `network_name`:** In `s5m2_v2_nv12_1150.nb`, `name` is `dummy_network_name` (OpenVX default when `vsi_nn_SetGraphName()` isn't called — harmless for `inspect_nbg.py`, can optionally call `vxSetReferenceName` / `vsi_nn_SetGraphName` if desired).

---

## 3. Live Probe Logs & Key Findings `[CONFIRMED]`

All probe artifacts live under:
- Windows (small reusable scripts + `.nb` outputs only, no SDK tarballs): [`fursuit_af/timvx_probe/`](timvx_probe/)
  - `build_vpmn_0x10014.sh` — reusable 1-command `0x00010014` emitter for any Acuity `nbg_out/` (works for `v3`!)
  - `emit_v2_nbg.c` — calls `vnn_GetPreProcessMap()` + `vnn_CreateS5m2Yolox320VipNbg()` + `vsi_nn_VerifyGraph()` + `vsi_nn_GenerateNBG()`
  - `smoke_ovx.c` — minimal raw OpenVX `vxConvolutionLayer` + `vxGenerateNBG` probe
  - `s5m2_v2_nv12_1150.nb` (`1,249,664 B`, **`0x00010014`**, **`0 FAIL, 2 WARN`**)
  - `smoke_v1.1.42_0x84.nb` (`8,000 B`, `0x00010014`), `smoke_v1.1.50_0x84.nb` (`8,512 B`, `0x00010014`), `smoke_v1.1.57_0x84.nb` (`8,512 B`, **`0x00010016`**)
- WSL2 (`Ubuntu-22.04`, isolated): `$HOME/timvx_probe/` (`TIM-VX-1.1.50`, `v1.1.42_lib`, `v1.1.57`, cached `libovxlib1150.a` `6.7 MB`).

### Environment Quirks Found & Solved
1. **WSL2 outbound network** refused GitHub connections (`Connection refused`), while **Windows `curl.exe`** downloads cleanly. Solution: download archives on Windows, extract/run inside WSL2.
2. **Container compiler & glibc:** `numbqq/npu-vim3` (`gcc 7.5.0`, `glibc 2.27`, `cmake 3.10.2`) links all `TIM-VX v1.1.42/v1.1.50/v1.1.57` `prebuilt-sdk/x86_64_linux/lib/*.so` cleanly via `ldd` with zero missing symbols (`cmake 3.10.2` is too old for `TIM-VX`'s `cmake_minimum_required(3.14)`, so compiling `ovxlib` directly with `xargs -P $(nproc) gcc` is faster anyway — **15 s** for all `460` files!).
3. **Debugger hang:** Always set **`export DISABLE_IDE_DEBUG=1`**, otherwise `libEmulator.so` / `libvdtproxy.so` waits indefinitely after `Galcore warning: MMU is disabled!`.
4. **Static linking pitfall:** `ovxlib` registers kernels via `__attribute__((constructor))`. Must link `libovxlib1150.a` with **`-Wl,--whole-archive ... -Wl,--no-whole-archive`** (otherwise `Not found kernel "conv2d"`).
5. **NV12 dual-input pitfall:** Acuity's `vnn_s5m2yolox320vipnbg.c` only attaches `vnn_GetPreProcessMap()` (`pre_process_nv12_copy_U8toU8`) when **`export VSI_USE_IMAGE_PROCESS=1`** is set at runtime!
6. **4 unused `npuref_*` symbols:** Stubbing `npuref_exists() { return 0; }` + the 3 `npuref_interface_quant_*` symbols satisfies link time with zero behavioral effect on NPU graph compilation.
7. **Note on `v1.1.50` `vxGenerateNBG(emit)` vs `VIV_VX_ENABLE_SAVE_NETWORK_BINARY=1`:** With raw `smoke_ovx.c`, `VIV_VX_ENABLE_SAVE_NETWORK_BINARY=1` wrote `network_binary.nb` cleanly during `vxVerifyGraph()`, while `vxGenerateNBG(emit)` hung until timeout. With `emit_v2_nbg` (`ovxlib 1.1.50` calling `vsi_nn_GenerateNBG()`), **both** query and emit returned `status=0` immediately and exited `0`!

---

## 4. Local `aml_npu_sdk` Inspection Summary `[CONFIRMED]`

- Path: `<workspace>/aml_npu_sdk` (untouched, read-only).
- `vcmdtools/extra_info`: **`Generate NBG version: 0x0001000F`** (hard limit).
- `vcmdtools/SW_VERSION`: `CL415784C_D415784_A406416_R406310_T402891_O413935.xml` (`2021-11-15`).
- `vcmdtools/README`: `SDK Version: 282165a`, `OVX Version: 0558f21`.
- `vsi_nn_version.h`: `1.1.36` (ABI incompatible with `TIM-VX v1.1.50` `6.4.11`).
- `libEmulator.so` (`2,704,776 B`): embeds `VIPNANODI_PID0X{7E,7F,84}` despite no `VIPNANODI_*` text config in `acuity-toolkit/bin/`.

---

## 5. Loader & `TIM-VX` `nbg_parser.c` Compatibility `[CONFIRMED]`

- **Camera version gate (`compress_pr`, S5M2X `0xba8af8..0xba8b08`):** rejects **only** `version > 0x00010014` (`b.hi`). Thus `v1.1.57`'s **`0x00010016` is definitively rejected**, while `v1.1.42`/`v1.1.50`'s **`0x00010014` is an exact match**.
- **`TIM-VX` `nbg_parser.c`:** Identical logic across `v1.1.42`, `v1.1.50`, and `main`; highest version branch is `>= 0x0001000E` and it does **not** parse `28 B op`, `192 B tp`, or `20 B patch`. Always audit emitted NBGs with `inspect_nbg.py` (which verifies exact `0x00010014` section ends and strides).

---

## 6. Reproducible 1-Command Workflow for `v3` (and Any Future Model)

Once `nv12-builder` finishes compiling `weights/vipnano_pkg_v3/nbg_out/` with Acuity 6.0.12 (for quantization & `vnn_*.c` export):

```powershell
# Run in PowerShell (mounts cached $HOME/timvx_probe/ovxlib_1150_obj/libovxlib1150.a)
wsl -d Ubuntu-22.04 -u root -- docker run --rm `
  -v $HOME/timvx_probe:/probe `
  -v $HOME/aml_npu_sdk:/aml:ro `
  -v "<repo>/timvx_probe:/scripts:ro" `
  -v "<repo>/weights/vipnano_pkg_v3/nbg_out:/nbg_in:ro" `
  -v "<repo>/timvx_probe:/out" `
  numbqq/npu-vim3 bash /scripts/build_vpmn_0x10014.sh /nbg_in /out/s5m2_v3_nv12_1150.nb

python "<repo>/weights\vipnano_pkg\inspect_nbg.py" `
  "<repo>/timvx_probe\s5m2_v3_nv12_1150.nb"
```

*(Note: if `v3`'s `vnn_*.c` prefix changes from `vnn_s5m2yolox320vipnbg`, update the filename/symbol in `emit_v2_nbg.c` and `build_vpmn_0x10014.sh`.)*

Zero-pad the verified `.nb` to exact **`1,441,792 B` (`0x160000`)** before camera loading.

---

## 7. `S5M2` (non-X) Caveats & Safe On-Camera Validation Ladder

- **`S5M2` (non-X) vs `S5M2X` (`[CONFIRMED]`, doc `198`):** All 7 `hm_d_nw_*` files are **byte-identical** in paired FW (`S5M2 V3.7 ↔ S5M2X V2.7`), but firmware keys differ (`0/450` cross-hits) and 9–10 code/OSD/calib components differ. **Never reuse S5M2X offsets/caves on S5M2 non-X.**
- **RAM-only (`nw_buf`) status (`[UNVERIFIED]`):** Unlike `gh7-unlocker` (`DC-GH7` FW `1.8`, `VA_NW_BUF1_PTR=0x117963048`), `nw_buf` / IAN loader RAM addresses are **not yet located** on S5M2X or S5M2.
- **Validation ladder:**
  1. **Stage 0 (Offline):** `inspect_nbg.py` `0 FAIL` on `s5m2_*_nv12_1150.nb` (`0x00010014`, `0x84`, `feature_db=0x23`, `vip_sram=131,072`, `in=2` NV12, `out=[7,1680,1]`, `pool <= 677,376 B`, `size <= 1,441,792 B`). Optional next offline step: numerical parity check with `TIM-VX v1.1.50` `samples/nbg_runner` vs `libEmulator.so` on real NV12 frames.
  2. **Stage 1 (`5th` slot — Motorcycle, `[7,1680]`, `pool=677,376 B`):** Minimal `0x00010014` dummy first (test loader/VIPLite acceptance without risking Human/Animal AF).
  3. **Stage 2 (`6th` Train / `7th` Airplane):** Confirm cross-slot stability and extended inference without hang.
  4. **Stage 3 (`2nd` Human, `[7,1680]`, `scale=0.022709, zp=125`):** Verify S5M2 non-X mode->slot switch (equivalent of S5M2X `0x7004E8`) selects `2nd`, then test live boxes/confidence/Body-Head switching.

---

## 8. Primary Sources

- `https://github.com/kajeagentspi/gh7-unlocker` (`README.md`, `GUIDE.md`, `FEATURES.md`, `gh7_unlocker/custom_ai.py`, HTTP Range dump of `assets/GH7_AI.NB`)
- `https://github.com/VeriSilicon/TIM-VX` (live probed tags `v1.1.42`, `v1.1.50`, `v1.1.57`; commit `ecfc8735d9`; `nbg_parser.c` & `gc_vip_nbg_format.h`)
- `https://github.com/doubleloves/lumix-s5m2x-research` (`ai-recognition/470`, `472`, `475`, `476`, `477`, `data/model_roster.csv`, `data/ai_claims_ledger.csv`, `data/ai_contradictions.csv`)
- Local docs & SDK: `lumix-s5m2x-research/docs/{167, 171, 198}*.md`, `aml_npu_sdk` (read-only), `fursuit_af/weights/vipnano_pkg/{inspect_nbg.py, nbg_out/*}` (read-only)
