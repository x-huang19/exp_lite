#!/usr/bin/env bash
set -euo pipefail

# Minimal training entry point for the new model.  The legacy PGLGNet and
# FreqLine curriculum scripts remain unchanged and can be selected separately.
GPU_LIST="${GPU_LIST:-0}"
RUN_NAME="${RUN_NAME:-bi_eg_pglg_lite_$(date +%Y%m%d_%H%M%S)}"
export CUDA_VISIBLE_DEVICES="${GPU_LIST}"

cd "$(dirname "$0")/.."
exec python train.py \
  --config-name train_pglg_lite_online \
  project_name="bi_eg_pglg_lite-${RUN_NAME}" \
  gpus="$(awk -F, '{print NF}' <<<"${GPU_LIST}")" \
  "$@"
