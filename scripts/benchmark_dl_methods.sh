#!/bin/bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"

OUTPUT_DIR=${OUTPUT_DIR:-"$ROOT_DIR/png/dl_method_benchmark"}
PYTHON_BIN=${PYTHON_BIN:-python3}
CUDA_IDX=${CUDA_IDX:-0}
SEGMENT_LENGTH=${SEGMENT_LENGTH:-256}
FREQ_NUM=${FREQ_NUM:-256}
BATCH_SIZE=${BATCH_SIZE:-1}
WARMUP=${WARMUP:-20}
REPEATS=${REPEATS:-100}
DUAL_UPSAMPLETYPE=${DUAL_UPSAMPLETYPE:-carafe}

FLDNET_CHECKPOINT=${FLDNET_CHECKPOINT:-"/workplace/exp_lite/model/20260106/FLDNet_offline_last_localloss.ckpt"}
DUALFLDNET_CHECKPOINT=${DUALFLDNET_CHECKPOINT:-"/workplace/exp_lite/model/20260106/model_256_dual_339_v2.ckpt"}
TRANSFUSE_CHECKPOINT=${TRANSFUSE_CHECKPOINT:-"/workplace/exp_lite/log/2026-03-25-TransFuse-lr4e-framelength256-online_ger-locallossTrue/TransFuse/line_dataset_cycv1/train/lightning_logs/version_10/checkpoints/model_transfuse.ckpt"}

METHODS=${METHODS:-"FLDNet DualFLDNet TransFuse"}

# Set SKIP_CHECKPOINTS=1 to benchmark architecture cost without loading ckpt files.
SKIP_CHECKPOINTS=${SKIP_CHECKPOINTS:-0}

# shellcheck disable=SC2206
METHOD_ARGS=($METHODS)

CMD=(
  "$PYTHON_BIN" benchmark_dl_methods.py
  --output-dir "$OUTPUT_DIR"
  --methods "${METHOD_ARGS[@]}"
  --segment-length "$SEGMENT_LENGTH"
  --freq-num "$FREQ_NUM"
  --batch-size "$BATCH_SIZE"
  --warmup "$WARMUP"
  --repeats "$REPEATS"
  --cuda-idx "$CUDA_IDX"
  --dual-upsampletype "$DUAL_UPSAMPLETYPE"
)

if [ "$SKIP_CHECKPOINTS" = "1" ]; then
  CMD+=(--skip-checkpoints)
else
  CMD+=(
    --fldnet-checkpoint "$FLDNET_CHECKPOINT"
    --dualfldnet-checkpoint "$DUALFLDNET_CHECKPOINT"
    --transfuse-checkpoint "$TRANSFUSE_CHECKPOINT"
  )
fi

"${CMD[@]}"
