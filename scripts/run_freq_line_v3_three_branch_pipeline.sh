#!/usr/bin/env bash
set -euo pipefail

stage="initialization"
trap 'status=$?; if (( status != 0 )); then echo "Three-branch pipeline failed during ${stage} (exit ${status})" >&2; fi' EXIT

usage() {
    echo "Usage: $0 [--gpu 0,1] [--frame-num 256] [--lr-config cycv1] [--eval-mode outsnr] [--run-root PATH]"
}

gpu="0,1"
frame_num=256
lr_config=cycv1
eval_mode=outsnr
run_root=""
while (( $# > 0 )); do
    case "$1" in
        --gpu) gpu=$2; shift 2 ;;
        --frame-num) frame_num=$2; shift 2 ;;
        --lr-config) lr_config=$2; shift 2 ;;
        --eval-mode) eval_mode=$2; shift 2 ;;
        --run-root) run_root=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd "${script_dir}/.." && pwd)
cd "$repo_dir"
timestamp=$(date +%Y%m%d_%H%M%S)
if [ -z "$run_root" ]; then
    run_root="${repo_dir}/runs/freq_line_v3_three_branch/${timestamp}"
elif [[ "$run_root" != /* ]]; then
    run_root="${repo_dir}/${run_root}"
fi
mkdir -p "$run_root"

IFS=',' read -r -a gpu_ids <<< "$gpu"
gpu_count=${#gpu_ids[@]}
eval_gpu=${gpu_ids[0]}
git_commit=${GIT_COMMIT:-}
if [ -z "$git_commit" ]; then
    git_commit=$(git rev-parse HEAD 2>/dev/null || true)
fi
git_commit=${git_commit:-unknown}
export GIT_COMMIT="$git_commit"
python_bin=${PYTHON_BIN:-python}
if ! command -v "$python_bin" >/dev/null 2>&1; then
    if [ -x /workplace/conda/bin/python ]; then
        python_bin=/workplace/conda/bin/python
    elif command -v python3 >/dev/null 2>&1; then
        python_bin=python3
    else
        echo "Python interpreter not found; set PYTHON_BIN" >&2
        exit 1
    fi
fi

branch_names=(online_ger offline online_ger_noaugment)
train_types=(online_ger offline online_ger)
augment_flags=(True True False)

printf 'branch\ttrain_type\taugment\tmanifest\tevaluation_mode\n' > "${run_root}/pipeline.tsv"
for index in "${!branch_names[@]}"; do
    branch=${branch_names[$index]}
    train_type=${train_types[$index]}
    augment=${augment_flags[$index]}
    branch_dir="${run_root}/${branch}"
    manifest="${branch_dir}/best_checkpoint.json"
    project="FreqLineNetV3-${timestamp}-${branch}"
    mkdir -p "$branch_dir"

    stage="${branch}: training"
    bash scripts/run_line_spec_v2.sh \
        train "$gpu_count" line_dataset FreqLineNetV3 "$lr_config" "$gpu" \
        "$frame_num" "$train_type" "$augment" "$project" "$manifest" \
        2>&1 | tee "${branch_dir}/train.log"

    stage="${branch}: manifest validation"
    checkpoint=$("$python_bin" scripts/read_best_checkpoint.py "$manifest" --field best_model_path)

    stage="${branch}: spec_line_inference"
    bash scripts/spec_line_inference.sh \
        FreqLineNetV3 "$project" "$index" "$eval_gpu" "$checkpoint" "$frame_num" "$eval_mode" \
        2>&1 | tee "${branch_dir}/inference.log"

    printf '%s\t%s\t%s\t%s\t%s\n' \
        "$branch" "$train_type" "$augment" "$manifest" "$eval_mode" >> "${run_root}/pipeline.tsv"
    touch "${branch_dir}/COMPLETE"
done

stage="complete"
touch "${run_root}/COMPLETE"
echo "Three-branch pipeline completed: ${run_root}"
