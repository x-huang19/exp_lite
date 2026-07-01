#!/bin/bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"

TXT_DIR=${TXT_DIR:-"$ROOT_DIR/data/simulate_data_test_frame256"}
OUTPUT_DIR=${OUTPUT_DIR:-"$ROOT_DIR/png/visual_method_single"}
CUDA_IDX=${CUDA_IDX:-0}
SAMPLES_PER_SNR=${SAMPLES_PER_SNR:-20}
SELECTION_MODE=${SELECTION_MODE:-index_list} # index_list dual_lla_topk
DUAL_TOPK=${DUAL_TOPK:-10}
SAMPLE_INDICES_PER_SNR=${SAMPLE_INDICES_PER_SNR:-snr_-28_val:516}
SEGMENT_LENGTH=${SEGMENT_LENGTH:-256}
FREQ_NUM=${FREQ_NUM:-256}
THRESHOLD=${THRESHOLD:-0.5}
METHODS=${METHODS:-"PGLGNet"}

FLDNET_CHECKPOINT=${FLDNET_CHECKPOINT:-}
DUALFLDNET_CHECKPOINT=${DUALFLDNET_CHECKPOINT:-}
TRANSFUSE_CHECKPOINT=${TRANSFUSE_CHECKPOINT:-}
PGLGNET_CHECKPOINT=${PGLGNET_CHECKPOINT:-"/workplace/exp_lite/log/2026-07-01-PGLGNet-lr4e-framelength256-online_ger-locallossTrue-noaugment/PGLGNet/line_dataset_cycv1/train/lightning_logs/version_26/checkpoints/global_step=84.0-tra_loss=0.028-val_LLA=0.874.ckpt"}

TXT_NAMES=(
  # snr_-10_val
  # snr_-12_val
  # snr_-14_val
  # snr_-16_val
  # snr_-18_val
  snr_-20_val
  snr_-22_val
  snr_-24_val
  snr_-26_val
  snr_-28_val
)

CMD=(
  python3 visual_method.py
  --txt-dir "$TXT_DIR"
  --txt-names "${TXT_NAMES[@]}"
  --output-dir "$OUTPUT_DIR"
  --samples-per-snr "$SAMPLES_PER_SNR"
  --selection-mode "$SELECTION_MODE"
  --dual-topk "$DUAL_TOPK"
  --segment-length "$SEGMENT_LENGTH"
  --freq-num "$FREQ_NUM"
  --threshold "$THRESHOLD"
  --cuda-idx "$CUDA_IDX"
)
# shellcheck disable=SC2206
METHOD_ARGS=($METHODS)
CMD+=(--methods "${METHOD_ARGS[@]}")
if [ -n "$FLDNET_CHECKPOINT" ]; then
  CMD+=(--fldnet-checkpoint "$FLDNET_CHECKPOINT")
fi
if [ -n "$DUALFLDNET_CHECKPOINT" ]; then
  CMD+=(--dualfldnet-checkpoint "$DUALFLDNET_CHECKPOINT")
fi
if [ -n "$SAMPLE_INDICES_PER_SNR" ]; then
  # shellcheck disable=SC2206
  SAMPLE_INDEX_ARGS=($SAMPLE_INDICES_PER_SNR)
  CMD+=(--sample-indices-per-snr "${SAMPLE_INDEX_ARGS[@]}")
fi
if [ -n "$TRANSFUSE_CHECKPOINT" ]; then
  CMD+=(--transfuse-checkpoint "$TRANSFUSE_CHECKPOINT")
fi
if [ -n "$PGLGNET_CHECKPOINT" ]; then
  CMD+=(--pglgnet-checkpoint "$PGLGNET_CHECKPOINT")
fi

"${CMD[@]}"
