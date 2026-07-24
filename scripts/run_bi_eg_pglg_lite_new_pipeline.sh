#!/usr/bin/env bash
set -euo pipefail

GPU_LIST="${GPU_LIST:-0,1}"
DATA_ROOT="${DATA_ROOT:-/data/gpfs/panguanglin/cds/huangxian/freq_line_new_0724}"
SEED="${SEED:-20260724}"
SNRS="${SNRS:-20,22,24,26,28}"
TRAIN_SAMPLES="${TRAIN_SAMPLES:-5400}"
VAL_SAMPLES="${VAL_SAMPLES:-600}"
TEST_SAMPLES="${TEST_SAMPLES:-600}"
RUN_LOG_ROOT="${RUN_LOG_ROOT:-${DATA_ROOT}/runs}"
PYTHON_BIN="${PYTHON_BIN:-/workplace/conda/bin/python}"

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
mkdir -p "$RUN_LOG_ROOT"
exec > >(tee -a "${RUN_LOG_ROOT}/pipeline.log") 2>&1

echo "pipeline start: gpu=${GPU_LIST} data_root=${DATA_ROOT} snrs=${SNRS}"
manifest_current=false
if [ -f "${DATA_ROOT}/dataset_manifest.json" ]; then
    manifest_current="$(${PYTHON_BIN} - "${DATA_ROOT}/dataset_manifest.json" <<'PY'
import json, sys
try:
    payload = json.load(open(sys.argv[1], encoding="utf-8"))
    print(str(payload.get("format_version") == 2 and
              payload.get("manifest_fields") == ["spec", "mask_obs", "is_noise_only", "valid_mask", "mask_latent"]).lower())
except Exception:
    print("false")
PY
    )"
fi
if [ "${manifest_current}" != true ]; then
    echo "dataset manifest is missing or stale; regenerating semantic-v2 data"
    "${PYTHON_BIN}" scripts/generate_freq_line_new_dataset.py \
        --output-dir "${DATA_ROOT}" \
        --snrs "${SNRS}" \
        --train-samples "${TRAIN_SAMPLES}" \
        --val-samples "${VAL_SAMPLES}" \
        --test-samples "${TEST_SAMPLES}" \
        --seed "${SEED}"
else
    echo "current dataset manifest exists; generation skipped"
fi
    "${PYTHON_BIN}" scripts/verify_freq_line_new_dataset.py --root "${DATA_ROOT}"

for branch in online_ger online offline; do
    echo "===== start branch: ${branch} ====="
    CUDA_VISIBLE_DEVICES="${GPU_LIST}" "${PYTHON_BIN}" scripts/train_bi_eg_pglg_lite_new.py \
        train_type="${branch}" \
        seed="${SEED}" \
        gpus="$(awk -F, '{print NF}' <<<"${GPU_LIST}")" \
        new_data_root="${DATA_ROOT}" \
        project_name="bi_eg_pglg_lite_new_0724-${branch}" \
        2>&1 | tee "${RUN_LOG_ROOT}/${branch}.log"
    echo "===== complete branch: ${branch} ====="
done
echo "pipeline complete: ${DATA_ROOT}"
