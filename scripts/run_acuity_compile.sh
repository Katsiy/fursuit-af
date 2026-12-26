#!/usr/bin/env bash
set -euo pipefail

# S5M2 VIPNano-DI (hw_target=0x84) Acuity / Pegasus ONNX -> UINT8 NV12 NBG compile script
# Confirmed target in libEmulator.so: VIPNANODI_PID0X84
# Matches camera VPMN contract (docs 167/171/470/472/475):
#   - 2 inputs: Y [320,256,1,1] + UV [320,128,1,1], UINT8, quan=NONE, scale=1.0
#   - layer[0]: com.vivantecorp.extension.evis.pre_process_nv12_copy_U8toU8
#   - 1 output: dims=[7,1680,1] (exported from ONNX [1,1680,7]), UINT8 asymmetric_affine
#   - reverse_channel=false (deploy ONNX expects RGB, NOT BGR)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

NAME="s5m2_yolox320_vip_v4"
ONNX_FILE="${SCRIPT_DIR}/s5m2_yolox320_vip_v4_deploy.onnx"
OUT_DIR="${SCRIPT_DIR}/nbg_out"
NBG_DIR="${SCRIPT_DIR}/nbg_out_nbg_viplite"
INPUT_META="${OUT_DIR}/${NAME}_inputmeta.yml"
LOG_FILE="${OUT_DIR}/compile.log"

ACUITY_BIN_DIR="/workspace/aml_npu_sdk/acuity-toolkit/bin"
if [[ -d "${ACUITY_BIN_DIR}/acuitylib" ]]; then
  if [[ ! -L "${ACUITY_BIN_DIR}/pegasus" ]]; then
    ln -sf "./acuitylib/pegasus" "${ACUITY_BIN_DIR}/pegasus"
  fi
  export PYTHONPATH="${ACUITY_BIN_DIR}:${PYTHONPATH:-}"
fi

PEGASUS_BIN="${PEGASUS_BIN:-${ACUITY_BIN_DIR}/pegasus}"
VIV_SDK="${VIV_SDK:-${ACUITY_BIN_DIR}/vcmdtools}"
OPTIMIZE_TARGET="${OPTIMIZE_TARGET:-VIPNANODI_PID0X84}"
PACK_FLAG="${PACK_FLAG:---pack-nbg-viplite}"

echo "=== Acuity / Pegasus Compile (NV12 Dual-Input) ==="
echo "  WORKDIR         : ${SCRIPT_DIR}"
echo "  ONNX_FILE       : ${ONNX_FILE}"
echo "  PEGASUS_BIN     : ${PEGASUS_BIN}"
echo "  VIV_SDK         : ${VIV_SDK}"
echo "  OPTIMIZE_TARGET : ${OPTIMIZE_TARGET}"
echo "  PACK_FLAG       : ${PACK_FLAG}"

mkdir -p "${OUT_DIR}"
: > "${LOG_FILE}"

# 1. Import ONNX
echo "[1/4] pegasus import onnx ..." | tee -a "${LOG_FILE}"
"${PEGASUS_BIN}" import onnx \
  --model "${ONNX_FILE}" \
  --output-model "${OUT_DIR}/${NAME}.json" \
  --output-data "${OUT_DIR}/${NAME}.data" \
  2>&1 | tee -a "${LOG_FILE}"

# 2. Generate exact Acuity inputmeta (mean=0, scale=1 since /255 is folded into Conv1)
#    then patch reverse_channel=false and enable NV12 EVIS preproc node (2 inputs: Y + UV).
echo "[2/4] pegasus generate inputmeta + patch NV12 preproc ..." | tee -a "${LOG_FILE}"
"${PEGASUS_BIN}" generate inputmeta \
  --model "${OUT_DIR}/${NAME}.json" \
  --input-meta-output "${INPUT_META}" \
  --channel-mean-value "0 0 0 1" \
  --source-file "${SCRIPT_DIR}/dataset.txt" \
  2>&1 | tee -a "${LOG_FILE}"

python3 - "${INPUT_META}" << 'PYEOF' | tee -a "${LOG_FILE}"
import re, sys
from pathlib import Path

meta_path = Path(sys.argv[1])
text = meta_path.read_text(encoding="utf-8")

# Fix R/B channel order: PyTorch deploy ONNX expects RGB, not BGR.
text, n_rev = re.subn(r"(?m)^(\s*reverse_channel:\s*)true\s*$", r"\1false", text)
# Enable Vivante EVIS NV12 dual-input preprocessing node (Y 320x256 + UV 320x128).
text, n_add = re.subn(r"(?m)^(\s*add_preproc_node:\s*)false\s*$", r"\1true", text)
text, n_typ = re.subn(r"(?m)^(\s*preproc_type:\s*)\S+\s*$", r"\1IMAGE_NV12", text)

# Ensure preproc_image_size: [320, 256] is present under preproc_node_params.
if "preproc_image_size:" not in text:
    text = re.sub(
        r"(?m)^(\s*)(preproc_type:\s*IMAGE_NV12\s*)$",
        r"\1\2\n\1preproc_image_size:\n\1- 320\n\1- 256",
        text,
        count=1,
    )

# Sanity checks
for label, needle in [
    ("reverse_channel: false", "reverse_channel: false"),
    ("add_preproc_node: true", "add_preproc_node: true"),
    ("preproc_type: IMAGE_NV12", "preproc_type: IMAGE_NV12"),
]:
    if needle not in text:
        raise SystemExit(f"ERROR: failed to patch '{label}' in {meta_path}")

meta_path.write_text(text, encoding="utf-8")
print(f"  Patched {meta_path.name}: reverse_channel={n_rev}, add_preproc_node={n_add}, preproc_type={n_typ}")
PYEOF

# 3. Quantize (UINT8 asymmetric affine using 120-image NV12 calib set)
echo "[3/4] pegasus quantize (uint8 asymmetric_affine, 150 iters) ..." | tee -a "${LOG_FILE}"
"${PEGASUS_BIN}" quantize \
  --model "${OUT_DIR}/${NAME}.json" \
  --model-data "${OUT_DIR}/${NAME}.data" \
  --with-input-meta "${INPUT_META}" \
  --batch-size 1 \
  --device CPU \
  --model-quantize "${OUT_DIR}/${NAME}_uint8.quantize" \
  --quantizer asymmetric_affine \
  --qtype uint8 \
  --algorithm normal \
  --rebuild \
  --iterations 150 \
  2>&1 | tee -a "${LOG_FILE}"

# 4. Export OVXLIB + NBG
#    Known Acuity 6.0.12 quirk: --pack-nbg-viplite raises FileNotFoundError for
#    .../nbg_out_nbg_unify AFTER network_binary.nb and nbg_meta.json are fully written.
NB_FILE="${NBG_DIR}/network_binary.nb"
BUILD_TS="$(date +%s)"
echo "[4/4] pegasus export ovxlib (${OPTIMIZE_TARGET}, ${PACK_FLAG}) ..." | tee -a "${LOG_FILE}"
EXPORT_ARGS=(
  export ovxlib
  --model "${OUT_DIR}/${NAME}.json"
  --model-data "${OUT_DIR}/${NAME}.data"
  --dtype quantized
  --model-quantize "${OUT_DIR}/${NAME}_uint8.quantize"
  --batch-size 1
  --save-fused-graph
  --target-ide-project linux64
  --with-input-meta "${INPUT_META}"
  --output-path "${OUT_DIR}/${NAME}_nbg"
  --optimize "${OPTIMIZE_TARGET}"
  "${PACK_FLAG}"
  --viv-sdk "${VIV_SDK}"
)

set +e
"${PEGASUS_BIN}" "${EXPORT_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
EXPORT_RC=${PIPESTATUS[0]}
set -e

if [[ ${EXPORT_RC} -ne 0 ]]; then
  if [[ -s "${NB_FILE}" ]] && [[ "$(stat -c%Y "${NB_FILE}")" -ge "${BUILD_TS}" ]] && grep -q "nbg_out_nbg_unify" "${LOG_FILE}"; then
    echo "[WARN] Ignored known Acuity post-NBG FileNotFoundError (nbg_out_nbg_unify); fresh ${NB_FILE} exists." | tee -a "${LOG_FILE}"
  else
    echo "[ERROR] pegasus export failed (rc=${EXPORT_RC}) without producing a fresh ${NB_FILE}." | tee -a "${LOG_FILE}"
    exit "${EXPORT_RC}"
  fi
fi

echo "" | tee -a "${LOG_FILE}"
echo "=== Build Summary & S5M2 Contract Audit ===" | tee -a "${LOG_FILE}"
if [[ -f "${SCRIPT_DIR}/inspect_nbg.py" && -s "${NB_FILE}" ]]; then
  python3 "${SCRIPT_DIR}/inspect_nbg.py" "${NB_FILE}" 2>&1 | tee -a "${LOG_FILE}"
else
  find "${SCRIPT_DIR}" -maxdepth 4 \( -name "*.nb" -o -name "*.vpmn" \) | while read -r f; do
    echo "  NBG file: ${f} ($(stat -c%s "${f}") bytes)" | tee -a "${LOG_FILE}"
  done
fi
grep -iE "pool|coef|version|target|memory|error|fail|VPMN|nv12|pre_process" "${LOG_FILE}" | tail -n 50 || true
