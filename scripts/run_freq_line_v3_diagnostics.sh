#!/usr/bin/env bash
set -euo pipefail

gpu="0"
epochs=10
run_root=""
while (( $# > 0 )); do
    case "$1" in
        --gpu) gpu=$2; shift 2 ;;
        --epochs) epochs=$2; shift 2 ;;
        --run-root) run_root=$2; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--gpu 0] [--epochs 10] [--run-root PATH]"
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd "${script_dir}/.." && pwd)
cd "$repo_dir"
timestamp=$(date +%Y%m%d_%H%M%S)
if [ -z "$run_root" ]; then
    run_root="${repo_dir}/runs/freq_line_v3_diagnostics/${timestamp}"
elif [[ "$run_root" != /* ]]; then
    run_root="${repo_dir}/${run_root}"
fi
mkdir -p "$run_root"

python_bin=${PYTHON_BIN:-python}
if ! command -v "$python_bin" >/dev/null 2>&1; then
    python_bin=/workplace/conda/bin/python
fi
export CUDA_VISIBLE_DEVICES="$gpu"

names=(D0_no_augment D1_intermittency D2_frequency_jitter D3_time_masking D4_full_augment)
augmentments=(
    "data.dataset.intermittency=False data.dataset.freq_shift=False data.dataset.time_masking=False"
    "data.dataset.intermittency=True data.dataset.freq_shift=False data.dataset.time_masking=False"
    "data.dataset.intermittency=False data.dataset.freq_shift=True data.dataset.time_masking=False"
    "data.dataset.intermittency=False data.dataset.freq_shift=False data.dataset.time_masking=True"
    "data.dataset.intermittency=True data.dataset.freq_shift=True data.dataset.time_masking=True"
)

printf 'experiment,best_val_line_f1,best_val_LLA,best_val_loss,val_bce_positive,val_bce_negative,val_pred_positive_ratio,val_prob_on_positive,val_prob_on_negative\n' > "${run_root}/summary.csv"
for index in "${!names[@]}"; do
    name=${names[$index]}
    branch_dir="${run_root}/${name}"
    manifest="${branch_dir}/best_checkpoint.json"
    mkdir -p "$branch_dir"
    stage_overrides=${augmentments[$index]}
    project="FreqLineNetV3-diagnostic-${timestamp}-${name}"

    # shellcheck disable=SC2086
    "$python_bin" train.py --config-name train_freq_line_v3 \
        project_name="$project" train_type=freq_line_v3 seed=6 gpus=1 \
        data.dataset.snr=-20 data.dataset.random_snr=False \
        data.dataloader.batch_size=4 data.dataloader.val_batch_size=4 \
        optim/algo=adamw optim.algo.lr=3e-5 optim.algo.weight_decay=1e-4 \
        optim/schedule=constant trainer.max_epochs="$epochs" trainer.limit_val_batches=1.0 \
        +save_best_manifest=True "+best_manifest_path='$manifest'" \
        hydra.run.dir="${branch_dir}/hydra" $stage_overrides \
        2>&1 | tee "${branch_dir}/train.log"

    checkpoint=$("$python_bin" scripts/read_best_checkpoint.py "$manifest" --field best_model_path)
    config_path=$("$python_bin" scripts/read_best_checkpoint.py "$manifest" --field config_path)
    "$python_bin" -m src.evaluate_freq_line_v3 \
        --config "$config_path" --checkpoint "$checkpoint" \
        --output-dir "${branch_dir}/eval_best" --device cuda --num-visualizations 0 \
        2>&1 | tee "${branch_dir}/eval.log"

    "$python_bin" -c 'import csv,json,sys; d=json.load(open(sys.argv[1])); row={"experiment":sys.argv[2], "best_val_line_f1":d.get("f1",0.0), "best_val_LLA":d.get("val_LLA",0.0), "best_val_loss":d.get("loss_total",0.0), "val_bce_positive":d.get("bce_positive",0.0), "val_bce_negative":d.get("bce_negative",0.0), "val_pred_positive_ratio":d.get("pred_positive_ratio",0.0), "val_prob_on_positive":d.get("prob_on_positive",0.0), "val_prob_on_negative":d.get("prob_on_negative",0.0)}; f=open(sys.argv[3],"a",newline=""); csv.DictWriter(f,fieldnames=row).writerow(row); f.close()' \
        "${branch_dir}/eval_best/metrics.json" "$name" "${run_root}/summary.csv"
done

{
    echo "# FreqLineNetV3 augmentation diagnostics"
    echo
    echo "| experiment | best F1 | best LLA | best loss | val BCE+ | val BCE- | pred positive ratio | prob on positive | prob on negative |"
    echo "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    tail -n +2 "${run_root}/summary.csv" | while IFS=, read -r experiment f1 lla loss bce_pos bce_neg pred_ratio prob_pos prob_neg; do
        echo "| ${experiment} | ${f1} | ${lla} | ${loss} | ${bce_pos} | ${bce_neg} | ${pred_ratio} | ${prob_pos} | ${prob_neg} |"
    done
} > "${run_root}/summary.md"

touch "${run_root}/COMPLETE"
echo "FreqLineNetV3 diagnostics completed: ${run_root}"
