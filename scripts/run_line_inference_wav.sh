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
#   SEGMENT_LENGTH=64
#   FREQ_NUM=256
#   FREQ_LOW=0
#   PLOT=True
#   VIS_FEATURES=False
#   FEATURE_DIR=/path/to/feature_dir

WAV_PATH="${1:-}"
OUT_DIR="${2:-}"
WAV_DIR="${WAV_DIR:-}"

if [[ ( -z "${WAV_PATH}" && -z "${WAV_DIR}" ) || -z "${OUT_DIR}" ]]; then
  echo "Usage: bash scripts/run_line_inference_wav.sh /path/to/audio.wav /path/to/output_dir"
  echo "   or: WAV_DIR=/path/to/wav_dir bash scripts/run_line_inference_wav.sh /dev/null /path/to/output_dir"
  exit 1
fi

CHECKPOINT="${CHECKPOINT:-}"
GPU_ID="${GPU_ID:-0}"
TH="${TH:-0.5}"
SEGMENT_LENGTH="${SEGMENT_LENGTH:-256}"
FREQ_NUM="${FREQ_NUM:-256}"
FREQ_LOW="${FREQ_LOW:-0}"
PLOT="${PLOT:-True}"
VIS_FEATURES="${VIS_FEATURES:-False}"
FEATURE_DIR="${FEATURE_DIR:-}"
MODEL="${MODEL:-FLDNet}"

EXTRA_ARGS=()
if [[ -n "${CHECKPOINT}" ]]; then
  EXTRA_ARGS+=("checkpoint=${CHECKPOINT}")
fi
if [[ -n "${FEATURE_DIR}" ]]; then
  EXTRA_ARGS+=("feature_vis_dir=${FEATURE_DIR}")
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

python line_inference_wav.py \
  ${WAV_DIR:+ +wav_dir="${WAV_DIR}"} \
  ${WAV_PATH:+ +wav_path="${WAV_PATH}"} \
  prediction="${OUT_DIR}" \
  gpu_id="${GPU_ID}" \
  th="${TH}" \
  segment_length="${SEGMENT_LENGTH}" \
  freq_num="${FREQ_NUM}" \
  +freq_low="${FREQ_LOW}" \
  plot="${PLOT}" \
  visualize_features="${VIS_FEATURES}" \
  "${EXTRA_ARGS[@]}"

# MODEL=DualFLDNet CHECKPOINT=/workplace/exp_lite/log/1230_DualFLDNet-DualFLDNet-lr4e-31e-6-outdim512-dropout0.5-framelength256-online_ger/DualFLDNet/line_dataset_cycv1/train/lightning_logs/version_10/checkpoints/model_256_dual_254.ckpt WAV_DIR=/data/gpfs/panguanglin/dataset/qiandao22/singletarget bash scripts/run_line_inference_wav.sh /dev/null ./png/qiandao22/singletarget
