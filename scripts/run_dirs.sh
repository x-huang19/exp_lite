#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   POS_DIRS=/path/pos_a,/path/pos_b NEG_DIRS=/path/neg_a bash scripts/run_dirs.sh /path/to/pred_dir /path/to/train.list /path/to/test.list
#   POS_DIRS='[/path/pos_a,/path/pos_b]' NEG_DIRS='[/path/neg_a]' bash scripts/run_dirs.sh /path/to/pred_dir /path/to/train.list /path/to/test.list
#
# Optional overrides (env vars):
#   MODEL=FLDNet|DualFLDNet
#   CHECKPOINT=/path/to/ckpt.pt
#   GPU_ID=0
#   TRAIN_RATIO=0.9
#   SEED=42
#   SKIP_EXISTING=true
#   SEGMENT_LENGTH=64
#   FREQ_NUM=256
#   FREQ_LOW=0
#   WAV_EXTS=.wav,.WAV

PRED_DIR="${1:-}"
TRAIN_LIST="${2:-}"
TEST_LIST="${3:-}"

POS_DIRS="${POS_DIRS:-}"
NEG_DIRS="${NEG_DIRS:-}"

if [[ -z "${PRED_DIR}" || -z "${TRAIN_LIST}" || -z "${TEST_LIST}" || -z "${POS_DIRS}" || -z "${NEG_DIRS}" ]]; then
  echo "Usage: POS_DIRS=/path/pos_a,/path/pos_b NEG_DIRS=/path/neg_a bash scripts/run_dirs.sh /path/to/pred_dir /path/to/train.list /path/to/test.list"
  exit 1
fi

CHECKPOINT="${CHECKPOINT:-}"
GPU_ID="${GPU_ID:-0}"
TRAIN_RATIO="${TRAIN_RATIO:-0.9}"
SEED="${SEED:-42}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"
SEGMENT_LENGTH="${SEGMENT_LENGTH:-256}"
FREQ_NUM="${FREQ_NUM:-256}"
FREQ_LOW="${FREQ_LOW:-30}"
WAV_EXTS="${WAV_EXTS:-}"
MODEL="${MODEL:-FLDNet}"

as_hydra_list() {
  local input="$1"
  if [[ "$input" =~ ^\[.*\]$ ]]; then
    echo "$input"
    return
  fi
  local IFS=','
  read -r -a parts <<< "$input"
  local out=""
  for item in "${parts[@]}"; do
    item="${item## }"
    item="${item%% }"
    if [[ -z "$item" ]]; then
      continue
    fi
    out+="${item},"
  done
  out="${out%,}"
  echo "[${out}]"
}

POS_DIRS_LIST=$(as_hydra_list "${POS_DIRS}")
NEG_DIRS_LIST=$(as_hydra_list "${NEG_DIRS}")

EXTRA_ARGS=()
if [[ -n "${CHECKPOINT}" ]]; then
  EXTRA_ARGS+=("checkpoint=${CHECKPOINT}")
fi
if [[ -n "${WAV_EXTS}" ]]; then
  EXTRA_ARGS+=("wav_exts=$(as_hydra_list "${WAV_EXTS}")")
fi
if [[ "${MODEL}" == "FLDNet" ]]; then
  EXTRA_ARGS+=(
    "model=FLDNet"
    "model.model_type=FLDNet"
    "model.ls_loss_weight=0.1"
    "model.freq_num=256"
    "model.is_add_vit=False"
  )
elif [[ "${MODEL}" == "DualFLDNet" ]]; then
  EXTRA_ARGS+=(
    "model=FLDNet"
    "model.model_type=DualBranchFLDNet"
    "model.upsampletype=carafe"
    "model.swin_img_size=[${SEGMENT_LENGTH},256]"
    "model.ls_loss_weight=0.1"
    "model.frame_num_max=${SEGMENT_LENGTH}"
    "model.freq_num=256"
    "model.is_add_vit=False"
  )
else
  echo "Unsupported MODEL: ${MODEL} (expected FLDNet or DualFLDNet)"
  exit 1
fi

python line_inference_dirs.py \
  pos_dirs="${POS_DIRS_LIST}" \
  neg_dirs="${NEG_DIRS_LIST}" \
  pred_dir="${PRED_DIR}" \
  train_list="${TRAIN_LIST}" \
  test_list="${TEST_LIST}" \
  train_ratio="${TRAIN_RATIO}" \
  seed="${SEED}" \
  skip_existing="${SKIP_EXISTING}" \
  gpu_id="${GPU_ID}" \
  segment_length="${SEGMENT_LENGTH}" \
  freq_num="${FREQ_NUM}" \
  freq_low="${FREQ_LOW}" \
  "${EXTRA_ARGS[@]}"

# MODEL=DualFLDNet CHECKPOINT=/workplace/exp_lite/model/20260106/model_256_dual_254_localloss.ckpt \
# POS_DIRS=/workplace/exp_lite/png/pos NEG_DIRS=/workplace/exp_lite/png/neg \
# bash scripts/run_dirs.sh /workplace/exp_lite/preds /workplace/exp_lite/train.list /workplace/exp_lite/test.list
# MODEL=FLDNet CHECKPOINT=/workplace/exp_lite/model/20260106/model_FLDNet_256_noaugment.ckpt \
# POS_DIRS=/workplace/exp_lite/png/pos NEG_DIRS=/workplace/exp_lite/png/neg \
# bash scripts/run_dirs.sh /workplace/exp_lite/preds /workplace/exp_lite/train.list /workplace/exp_lite/test.list
