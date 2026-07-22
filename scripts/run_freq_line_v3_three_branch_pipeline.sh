#!/usr/bin/env bash
set -euo pipefail

stage="initialization"
trap 'status=$?; if (( status != 0 )); then echo "Three-branch pipeline failed during ${stage} (exit ${status})" >&2; fi' EXIT

usage() {
    echo "Usage: $0 [--gpu 0,1] [--frame-num 256] [--lr-config cycv1|constant] [--lr 3e-5] [--mixed-lr 1e-5]"
    echo "       [--snrs 20,22,24,26,28] [--epochs-per-snr 10] [--mixed-epochs 10]"
    echo "       [--run-name NAME|--run-root PATH] [--start-branch NAME] [--start-stage NAME]"
    echo "       [--start-global-epoch N] [--resume-checkpoint PATH] [--skip-mixed] [--only-mixed]"
}

gpu="0,1"
frame_num=256
# Match the historical online_ger invocation by default.  Use
# ``--schedule constant --lr 3e-5`` for the stabilized fixed-LR ablation.
lr_config=cycv1
base_lr=3e-5
mixed_lr=1e-5
snrs="20,22,24,26,28"
epochs_per_snr=10
mixed_epochs=10
eval_mode=outsnr
run_root=""
run_name=""
start_branch=online_ger
start_stage=""
start_global_epoch=""
resume_checkpoint=""
skip_mixed=false
only_mixed=false
while (( $# > 0 )); do
    case "$1" in
        --gpu) gpu=$2; shift 2 ;;
        --frame-num) frame_num=$2; shift 2 ;;
        --lr-config) lr_config=$2; shift 2 ;;
        --schedule) lr_config=$2; shift 2 ;;
        --lr) base_lr=$2; shift 2 ;;
        --mixed-lr) mixed_lr=$2; shift 2 ;;
        --snrs) snrs=$2; shift 2 ;;
        --epochs-per-snr) epochs_per_snr=$2; shift 2 ;;
        --mixed-epochs) mixed_epochs=$2; shift 2 ;;
        --eval-mode) eval_mode=$2; shift 2 ;;
        --run-root) run_root=$2; shift 2 ;;
        --run-name) run_name=$2; shift 2 ;;
        --start-branch) start_branch=$2; shift 2 ;;
        --start-stage) start_stage=$2; shift 2 ;;
        --start-global-epoch) start_global_epoch=$2; shift 2 ;;
        --resume-checkpoint) resume_checkpoint=$2; shift 2 ;;
        --skip-mixed) skip_mixed=true; shift ;;
        --only-mixed) only_mixed=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

# Accept the historical spelling used in run notes while keeping one stable
# output directory name for the no-augmentation branch.
case "$start_branch" in
    online_ger_noaugment|"online_ger+augment=False") start_branch=online_noaugment ;;
esac

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd "${script_dir}/.." && pwd)
cd "$repo_dir"
timestamp=$(date +%Y%m%d_%H%M%S)
if [ -z "$run_root" ]; then
    if [ -n "$run_name" ]; then
        run_root="${repo_dir}/runs/freq_line_v3_three_branch/${run_name}"
    else
        run_root="${repo_dir}/runs/freq_line_v3_three_branch/${timestamp}"
    fi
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

branch_names=(online_ger offline online_noaugment)
train_types=(online_ger offline online_ger)
augment_flags=(True True False)

if [ -n "$start_stage" ] && [ -z "$start_global_epoch" ]; then
    case "$start_stage" in
        snr_-20|20) start_global_epoch=0 ;;
        snr_-22|22) start_global_epoch=$((epochs_per_snr)) ;;
        snr_-24|24) start_global_epoch=$((epochs_per_snr * 2)) ;;
        snr_-26|26) start_global_epoch=$((epochs_per_snr * 3)) ;;
        snr_-28|28) start_global_epoch=$((epochs_per_snr * 4)) ;;
        mixed) start_global_epoch=$((epochs_per_snr * 5)) ;;
        *) echo "Unknown start stage: $start_stage" >&2; usage; exit 2 ;;
    esac
fi
if [ "$skip_mixed" = true ]; then
    mixed_epochs=0
fi
if [ "$only_mixed" = true ]; then
    start_global_epoch=${start_global_epoch:-$((epochs_per_snr * 5))}
    epochs_per_snr=10
    mixed_epochs=10
fi
total_epochs=$((epochs_per_snr * 5 + mixed_epochs))
if [ -n "$start_global_epoch" ] && (( start_global_epoch < 0 || start_global_epoch >= total_epochs )); then
    echo "start global epoch must be in [0, ${total_epochs}): ${start_global_epoch}" >&2
    exit 2
fi

start_index=-1
for index in "${!branch_names[@]}"; do
    if [[ "${branch_names[$index]}" == "$start_branch" ]]; then
        start_index=$index
        break
    fi
done
if (( start_index < 0 )); then
    echo "Unknown start branch: ${start_branch}" >&2
    usage
    exit 2
fi

if [[ ! -s "${run_root}/pipeline.tsv" ]]; then
    printf 'branch\ttrain_type\taugment\tmanifest\tevaluation_mode\n' > "${run_root}/pipeline.tsv"
fi
for index in "${!branch_names[@]}"; do
    if (( index < start_index )); then
        continue
    fi
    branch=${branch_names[$index]}
    train_type=${train_types[$index]}
    augment=${augment_flags[$index]}
    branch_dir="${run_root}/${branch}"
    manifest="${branch_dir}/best_checkpoint.json"
    project="FreqLineNetV3-${timestamp}-${branch}"
    mkdir -p "$branch_dir"
    if [ -f "${branch_dir}/COMPLETE" ] && [ -z "$resume_checkpoint" ]; then
        echo "Skipping completed branch: ${branch}"
        continue
    fi

    stage="${branch}: training"
    export FREQ_LINE_CURRICULUM_STATE_PATH="${branch_dir}/curriculum_state.json"
    export FREQ_LINE_SNRS="$snrs"
    export FREQ_LINE_EPOCHS_PER_SNR="$epochs_per_snr"
    export FREQ_LINE_MIXED_EPOCHS="$mixed_epochs"
    export FREQ_LINE_BASE_LR="$base_lr"
    export FREQ_LINE_MIXED_LR="$mixed_lr"
    export FREQ_LINE_MIXED_LR_MODE="override"
    if [ "$lr_config" = "cycv1" ]; then
        # The legacy cyclic policy has no separate mixed-stage LR.  Keep its
        # base/max/phase unchanged so old and new models are comparable.
        export FREQ_LINE_MIXED_LR_MODE="legacy"
    fi
    export FREQ_LINE_START_GLOBAL_EPOCH="$start_global_epoch"
    export FREQ_LINE_MAX_EPOCHS=""
    if [ "$only_mixed" = true ]; then
        export FREQ_LINE_MAX_EPOCHS="$mixed_epochs"
    elif [ "$skip_mixed" = true ]; then
        export FREQ_LINE_MAX_EPOCHS=$((epochs_per_snr * 5))
    elif [ -n "$start_global_epoch" ]; then
        export FREQ_LINE_MAX_EPOCHS=$((epochs_per_snr * 5 + mixed_epochs - start_global_epoch))
    fi
    if [ -n "$resume_checkpoint" ]; then
        export FREQ_LINE_RESUME_CHECKPOINT="$resume_checkpoint"
        # A full Lightning checkpoint already carries global_epoch/step.  Do
        # not add a second schedule offset when restoring it.
        export FREQ_LINE_START_GLOBAL_EPOCH=""
    else
        unset FREQ_LINE_RESUME_CHECKPOINT || true
    fi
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
