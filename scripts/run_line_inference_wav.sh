#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/run_line_inference_wav.sh /path/to/audio.wav /path/to/output_dir
#   WAV_DIR=/path/to/wav_dir bash scripts/run_line_inference_wav.sh /dev/null /path/to/output_dir
#
# Optional overrides (env vars):
#   MODEL=FLDNet|DualFLDNet
#   CHECKPOINT=/path/to/ckpt.pt
#   GPU_ID=0
#   TH=0.5
#   TH_LIST=0.3,0.5,0.7
#   SEGMENT_LENGTH=64
#   FREQ_NUM=256
#   FREQ_LOW=0
#   FREQ_HIGH=512
#   BAND_NUM=2
#   PLOT=True
#   PLOT_MODE=separate|triplet|both
#   SAVE_INPUT_SPEC_MAT=False
#   VIS_FEATURES=False
#   FEATURE_DIR=/path/to/feature_dir
#
# Notes:
#   MODEL=DualFLDNet additionally writes input npy files, temp label npy files,
#   and prediction/test_real.list with "input_npy label_npy" pairs.

WAV_PATH="${1:-}"
OUT_DIR="${2:-}"
WAV_DIR="${WAV_DIR:-}"

if [[ ( -z "${WAV_PATH}" && -z "${WAV_DIR}" ) || -z "${OUT_DIR}" ]]; then
  echo "Usage: bash scripts/run_line_inference_wav.sh /path/to/audio.wav /path/to/output_dir"
  echo "   or: WAV_DIR=/path/to/wav_dir bash scripts/run_line_inference_wav.sh /dev/null /path/to/output_dir"
  exit 1
fi

CHECKPOINT="${CHECKPOINT:-/workplace/exp_lite/model/20260106/model_256_dual_254_localloss.ckpt}"
GPU_ID="${GPU_ID:-0}"
TH="${TH:-0.5}"
TH_LIST="${TH_LIST:-[0.5]}"
SEGMENT_LENGTH="${SEGMENT_LENGTH:-256}"
FREQ_NUM="${FREQ_NUM:-256}"
FREQ_LOW="${FREQ_LOW:-30}"
FREQ_HIGH="${FREQ_HIGH:-286}"
BAND_NUM="${BAND_NUM:-1}"
PLOT="${PLOT:-True}"
PLOT_MODE="${PLOT_MODE:-}"
SAVE_INPUT_SPEC_MAT="${SAVE_INPUT_SPEC_MAT:-False}"
VIS_FEATURES="${VIS_FEATURES:-False}"
FEATURE_DIR="${FEATURE_DIR:-}"
MODEL="${MODEL:-DualFLDNet}"

EXTRA_ARGS=()
if [[ -n "${CHECKPOINT}" ]]; then
  EXTRA_ARGS+=("checkpoint=${CHECKPOINT}")
fi
if [[ -n "${FEATURE_DIR}" ]]; then
  EXTRA_ARGS+=("feature_vis_dir=${FEATURE_DIR}")
fi
if [[ -n "${TH_LIST}" ]]; then
  EXTRA_ARGS+=("+th_list=${TH_LIST}")
fi
if [[ -n "${FREQ_HIGH}" ]]; then
  EXTRA_ARGS+=("freq_high=${FREQ_HIGH}")
fi
if [[ -n "${PLOT_MODE}" ]]; then
  EXTRA_ARGS+=("plot_mode=${PLOT_MODE}")
fi
if [[ "${MODEL}" == "FLDNet" ]]; then
  EXTRA_ARGS+=(
    "model=FLDNet"
    "model.model_type=FLDNet"
    "model.ls_loss_weight=0.1"
    "model.freq_num=${FREQ_NUM}"
    "model.is_add_vit=False"
  )
elif [[ "${MODEL}" == "DualFLDNet" ]]; then
  EXTRA_ARGS+=(
    "model=FLDNet"
    "model.model_type=DualBranchFLDNet"
    "model.upsampletype=carafe"
    "model.swin_img_size=[${SEGMENT_LENGTH},${FREQ_NUM}]"
    "model.ls_loss_weight=0.1"
    "model.frame_num_max=${SEGMENT_LENGTH}"
    "model.freq_num=${FREQ_NUM}"
    "model.is_add_vit=False"
  )
else
  echo "Unsupported MODEL: ${MODEL} (expected FLDNet or DualFLDNet)"
  exit 1
fi

python line_inference_wav.py \
  ${WAV_DIR:+ +wav_dir="${WAV_DIR}"} \
  ${WAV_PATH:+ +wav_path="${WAV_PATH}"} \
  prediction="${OUT_DIR}" \
  gpu_id="${GPU_ID}" \
  th="${TH}" \
  segment_length="${SEGMENT_LENGTH}" \
  freq_num="${FREQ_NUM}" \
  freq_low="${FREQ_LOW}" \
  band_num="${BAND_NUM}" \
  plot="${PLOT}" \
  save_input_spec_mat="${SAVE_INPUT_SPEC_MAT}" \
  visualize_features="${VIS_FEATURES}" \
  "${EXTRA_ARGS[@]}"

# MODEL=DualFLDNet CHECKPOINT=/workplace/exp_lite/model/20260106/model_256_dual_254_localloss.ckpt WAV_DIR=/workplace/exp_lite/png/data/ bash scripts/run_line_inference_wav.sh /dev/null /workplace/exp_lite/png/dalian/
# MODEL=FLDNet CHECKPOINT=/workplace/exp_lite/model/20260106/model_FLDNet_256_noaugment.ckpt WAV_DIR=/workplace/exp_lite/png/data/ bash scripts/run_line_inference_wav.sh /dev/null /workplace/exp_lite/png/dalian/
