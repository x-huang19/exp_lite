#!/usr/bin/env bash
set -euo pipefail

stage="initialization"
trap 'status=$?; if (( status != 0 )); then echo "FreqLineNetV3 failed during ${stage} (exit ${status})" >&2; fi' EXIT

usage() {
    echo "Usage: $0 {train|eval|all} [--gpu 0[,1]] [--frame-num 256] [--seed 6] [--manifest PATH] [--run-dir PATH] [--debug]"
}

if (( $# < 1 )); then
    usage
    exit 2
fi

mode=$1
shift
gpu="0"
frame_num=256
seed=6
manifest=""
run_dir=""
debug=false
while (( $# > 0 )); do
    case "$1" in
        --gpu) gpu=$2; shift 2 ;;
        --frame-num) frame_num=$2; shift 2 ;;
        --seed) seed=$2; shift 2 ;;
        --manifest) manifest=$2; shift 2 ;;
        --run-dir) run_dir=$2; shift 2 ;;
        --debug) debug=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done
if [[ "$mode" != "train" && "$mode" != "eval" && "$mode" != "all" ]]; then
    echo "Invalid mode: $mode" >&2
    usage
    exit 2
fi

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd "${script_dir}/.." && pwd)
cd "$repo_dir"
python_bin=${PYTHON_BIN:-python}
if ! command -v "$python_bin" >/dev/null 2>&1; then
    if [[ -x /workplace/conda/bin/python ]]; then
        python_bin=/workplace/conda/bin/python
    elif command -v python3 >/dev/null 2>&1; then
        python_bin=python3
    else
        echo "Python interpreter not found; set PYTHON_BIN" >&2
        exit 1
    fi
fi
timestamp=$(date +%Y%m%d_%H%M%S)
if [[ -z "$run_dir" ]]; then
    run_dir="${repo_dir}/runs/freq_line_v3/${timestamp}"
elif [[ "$run_dir" != /* ]]; then
    run_dir="${repo_dir}/${run_dir}"
fi
mkdir -p "$run_dir"

IFS=',' read -r -a gpu_ids <<< "$gpu"
gpu_count=${#gpu_ids[@]}
if (( gpu_count < 1 )); then
    echo "At least one GPU is required" >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="$gpu"

run_training() {
    stage="training"
    local manifest_path="${run_dir}/best_checkpoint.json"
    local git_commit=${GIT_COMMIT:-}
    if [[ -z "$git_commit" ]]; then
        git_commit=$(git rev-parse HEAD 2>/dev/null || true)
    fi
    if [[ -z "$git_commit" ]]; then
        git_commit="unknown"
    fi
    printf '%s\n' "$git_commit" > "${run_dir}/git_commit.txt"
    local -a overrides=(
        "seed=${seed}"
        "gpus=${gpu_count}"
        "git_commit=${git_commit}"
        "model.input_size=[${frame_num},256]"
        "model.frame_num_max=${frame_num}"
        "model.freq_num=256"
        "data.dataset.frame_num=${frame_num}"
        "data.dataset.n_frames=${frame_num}"
        "best_manifest_path=${manifest_path}"
        "hydra.run.dir=${run_dir}/hydra"
    )
    if [[ "$debug" == true ]]; then
        overrides+=(
            "trainer.max_epochs=2"
            "trainer.limit_train_batches=2"
            "trainer.limit_val_batches=1.0"
            "data.dataset.len_each_epoch=16"
            "data.dataloader.batch_size=2"
            "data.dataloader.num_workers=0"
            "model.channels=[16,32,64,128]"
            "model.depths=[1,1,1,1]"
            "model.global_config.num_heads=[2,4,4,8]"
            "model.global_config.depths=[1,1,1,1]"
            "model.decoder.channels=[128,64,32,16]"
        )
    fi
    "$python_bin" train.py --config-name train_freq_line_v3 "${overrides[@]}" 2>&1 | tee "${run_dir}/train.log"
    if [[ ! -f "$manifest_path" ]]; then
        echo "Training completed without manifest: $manifest_path" >&2
        exit 1
    fi
    manifest="$manifest_path"
}

run_evaluation() {
    stage="evaluation"
    if [[ -z "$manifest" ]]; then
        echo "eval mode requires --manifest PATH" >&2
        exit 2
    fi
    if [[ "$manifest" != /* ]]; then
        manifest="${repo_dir}/${manifest}"
    fi
    local checkpoint
    local config_path
    checkpoint=$("$python_bin" scripts/read_best_checkpoint.py "$manifest" --field best_model_path)
    config_path=$("$python_bin" scripts/read_best_checkpoint.py "$manifest" --field config_path)
    local eval_dir="${run_dir}/eval_best"
    "$python_bin" -m src.evaluate_freq_line_v3 \
        --config "$config_path" \
        --checkpoint "$checkpoint" \
        --split val \
        --output-dir "$eval_dir" 2>&1 | tee "${run_dir}/eval.log"
}

case "$mode" in
    train) run_training ;;
    eval) run_evaluation ;;
    all)
        if [[ -n "$manifest" ]]; then
            echo "all mode does not accept --manifest; it evaluates only its own training run" >&2
            exit 2
        fi
        run_training
        run_evaluation
        ;;
esac

stage="complete"
echo "FreqLineNetV3 ${mode} completed: ${run_dir}"
