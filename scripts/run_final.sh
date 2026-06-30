#!/usr/bin/env bash

# Compare checkpoints with independent inference processes.
#
# Example:
#   bash scripts/run_final.sh --cuda 0 \
#     DualFLDNet-Online-noaug=/workplace/exp_lite/log/2026-06-22-DualFLDNet-lr4e-framelength256-online_ger-locallossTrue-noaugment/DualFLDNet/line_dataset_cycv1/train/lightning_logs/version_10/checkpoints/last.ckpt \
#     DualFLDNet-offline=/workplace/exp_lite/model/20260623/DualFLDNet_offline.ckpt \
#     DualFLDNet-Online-aug=/workplace/exp_lite/model/20260623/DualFLDNet_0525_254.ckpt \
#     FLDNet-Online-aug=/workplace/exp_lite/model/20260623/FLDNet_2549.ckpt \
#     FLDNet-offline=/workplace/exp_lite/model/20260623/FLDNet_offline_256_209.ckpt \
#     TransFuse-online-aug=/workplace/exp_lite/model/20260623/model_transfuse.ckpt \
#     Swin-unet-aug=/workplace/exp_lite/model/20260623/SwinUnet_3314.ckpt
#
# Add or replace test data with:
#   --test 256:test_type:/path/to/test.list
#   --test 512:test_type:/path/to/a_directory_containing_txt_lists

set -uo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)

CUDA_IDX=0
THRESHOLD=0.5
BATCH_SIZE=32
OUTPUT_ROOT="$PROJECT_ROOT/result/final_comparison"
USE_DEFAULT_TESTS=true
DRY_RUN=false

declare -a MODEL_SPECS=()
declare -a TEST_SPECS=()
declare -a FAILED_RUNS=()

usage() {
    sed -n '3,18p' "$0"
    echo
    echo "Options:"
    echo "  --cuda N             CUDA device index (default: 0)"
    echo "  --threshold VALUE    Binary threshold (default: 0.5)"
    echo "  --batch-size N       Inference batch size (default: 32)"
    echo "  --output DIR         Result directory"
    echo "  --test SPEC          SPEC is FRAME:TYPE:PATH; repeatable"
    echo "  --no-default-tests   Only use data supplied through --test"
    echo "  --dry-run            Print tasks without starting Python"
    echo "  -h, --help           Show this help"
}

while (($# > 0)); do
    case "$1" in
        --cuda)
            CUDA_IDX=$2
            shift 2
            ;;
        --threshold)
            THRESHOLD=$2
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE=$2
            shift 2
            ;;
        --output)
            OUTPUT_ROOT=$2
            shift 2
            ;;
        --test)
            TEST_SPECS+=("$2")
            shift 2
            ;;
        --no-default-tests)
            USE_DEFAULT_TESTS=false
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *=*)
            MODEL_SPECS+=("$1")
            shift
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if ((${#MODEL_SPECS[@]} == 0)); then
    echo "At least one model checkpoint must be supplied as NAME=/path/model.ckpt." >&2
    usage >&2
    exit 2
fi

if [[ "$OUTPUT_ROOT" != /* ]]; then
    OUTPUT_ROOT="$PWD/$OUTPUT_ROOT"
fi

add_test_if_present() {
    local frame=$1
    local test_type=$2
    local path=$3

    if [[ -f "$path" || -d "$path" ]]; then
        TEST_SPECS+=("$frame:$test_type:$path")
    else
        echo "[skip] Test data not found: $path"
    fi
}

if [[ "$USE_DEFAULT_TESTS" == true ]]; then
    # SNR values normally covered by training.
    for frame in 256 512; do
        for snr in -10 -12 -14 -16 -18 -20 -22 -24 -26; do
            add_test_if_present \
                "$frame" \
                "in_snr" \
                "$PROJECT_ROOT/data/simulate_data_test_frame${frame}/snr_${snr}_val.txt"
        done
    done

    # SNR values outside the usual training range [-26, -18] dB.
    add_test_if_present 256 "out_snr" \
        "$PROJECT_ROOT/data/simulate_data_test_frame256/snr_-28_val.txt"
    add_test_if_present 256 "out_snr" \
        "$PROJECT_ROOT/data/simulate_data_test_frame256_outsnr/snr_-29_val.txt"
    add_test_if_present 256 "out_snr" \
        "$PROJECT_ROOT/data/simulate_data_test_frame256_outsnr/snr_-30_val.txt"
    add_test_if_present 512 "out_snr" \
        "$PROJECT_ROOT/data/simulate_data_test_frame512/snr_-28_val.txt"
    add_test_if_present 512 "out_snr" \
        "$PROJECT_ROOT/data/simulate_data_test_frame512/snr_-29_val.txt"
fi

if ((${#TEST_SPECS[@]} == 0)); then
    echo "No valid test data were selected." >&2
    exit 2
fi

resolve_model_type() {
    local label=$1

    case "$label" in
        DualFLDNet-*)
            echo "DualFLDNet"
            ;;
        FLDNet-*)
            echo "FLDNet"
            ;;
        TransFuse-*)
            echo "TransFuse"
            ;;
        Swin-unet-*|SwinUNet-*)
            echo "SwinUNet"
            ;;
        *)
            return 1
            ;;
    esac
}

append_model_config() {
    local model_type=$1
    local frame=$2
    local -n output_args=$3

    output_args+=(
        "model=FLDNet"
        "model.ls_loss_weight=0.1"
        "model.frame_num_max=$frame"
        "model.freq_num=256"
        "model.is_random_length_train=False"
        "model.is_add_vit=False"
    )

    case "$model_type" in
        FLDNet)
            output_args+=("model.model_type=FLDNet")
            ;;
        DualFLDNet)
            output_args+=(
                "model.model_type=DualBranchFLDNet"
                "model.upsampletype=carafe"
                "model.swin_img_size=[$frame,256]"
            )
            ;;
        TransFuse)
            output_args+=("model.model_type=TransFuse")
            ;;
        SwinUNet)
            output_args+=(
                "model.model_type=SwinUNet"
                "model.swin_unet_img_size=[$frame,256]"
            )
            ;;
    esac
}

collect_test_lists() {
    local path=$1
    local -n output_paths=$2

    if [[ -f "$path" ]]; then
        output_paths+=("$path")
        return
    fi

    while IFS= read -r list_path; do
        output_paths+=("$list_path")
    done < <(find "$path" -maxdepth 1 -type f \( -name "*.txt" -o -name "*.list" \) | sort)
}

run_one() {
    local label=$1
    local model_type=$2
    local checkpoint=$3
    local frame=$4
    local test_type=$5
    local testlist=$6
    local list_name
    local checkpoint_name
    local prediction
    local -a hydra_args=()

    checkpoint=$(realpath "$checkpoint")
    testlist=$(realpath "$testlist")
    list_name=$(basename "$testlist")
    list_name=${list_name%.*}
    checkpoint_name=$(basename "$checkpoint")
    checkpoint_name=${checkpoint_name%.ckpt}
    prediction="$OUTPUT_ROOT/$label/frame_$frame/$test_type/$list_name/$checkpoint_name"
    mkdir -p "$prediction"

    append_model_config "$model_type" "$frame" hydra_args
    hydra_args+=(
        "project_name=final_comparison"
        "experiment_name=$label"
        "task=classification"
        "checkpoint=$checkpoint"
        "testlist=$testlist"
        "test_type=norandom_length"
        "segment_length=$frame"
        "freq_num=256"
        "prediction=$prediction"
        "logits_save_path=$prediction"
        "gpu_num=1"
        "gpu_id=0"
        "batch_size=$BATCH_SIZE"
        "plot=False"
        "visualize_features=False"
        "th=$THRESHOLD"
        "+infer_mode=full"
        "+experiment_mode=final_comparison"
    )

    echo
    echo "============================================================"
    echo "model      : $label ($model_type)"
    echo "checkpoint : $checkpoint"
    echo "frame      : $frame"
    echo "test type  : $test_type"
    echo "test list  : $testlist"
    echo "output     : $prediction"
    echo "============================================================"

    if [[ "$DRY_RUN" == true ]]; then
        echo "[dry-run] CUDA_VISIBLE_DEVICES=$CUDA_IDX python3 specline_inference.py ..."
        return 0
    fi

    (
        cd "$PROJECT_ROOT" || exit 1
        CUDA_VISIBLE_DEVICES=$CUDA_IDX python3 specline_inference.py "${hydra_args[@]}"
    )
}

mkdir -p "$OUTPUT_ROOT"

for model_spec in "${MODEL_SPECS[@]}"; do
    label=${model_spec%%=*}
    checkpoint=${model_spec#*=}

    if ! model_type=$(resolve_model_type "$label"); then
        echo "Unsupported model label: $label" >&2
        echo "Expected a label beginning with DualFLDNet-, FLDNet-, TransFuse-, or Swin-unet-." >&2
        exit 2
    fi
    if [[ ! -f "$checkpoint" ]]; then
        echo "Checkpoint not found for $label: $checkpoint" >&2
        exit 2
    fi

    for test_spec in "${TEST_SPECS[@]}"; do
        IFS=: read -r frame test_type test_path <<< "$test_spec"
        if [[ "$frame" != "256" && "$frame" != "512" ]]; then
            echo "Only frame lengths 256 and 512 are supported: $test_spec" >&2
            exit 2
        fi
        if [[ -z "$test_type" || -z "$test_path" ]]; then
            echo "Invalid test specification: $test_spec" >&2
            exit 2
        fi

        test_lists=()
        collect_test_lists "$test_path" test_lists
        if ((${#test_lists[@]} == 0)); then
            echo "[skip] No .txt or .list files found in: $test_path"
            continue
        fi

        for testlist in "${test_lists[@]}"; do
            if ! run_one \
                "$label" \
                "$model_type" \
                "$checkpoint" \
                "$frame" \
                "$test_type" \
                "$testlist"; then
                FAILED_RUNS+=("$label|frame=$frame|type=$test_type|list=$testlist")
                echo "[failed] ${FAILED_RUNS[-1]}" >&2
            fi
        done
    done
done

echo
if ((${#FAILED_RUNS[@]} > 0)); then
    echo "Completed with ${#FAILED_RUNS[@]} failed inference run(s):" >&2
    printf '  %s\n' "${FAILED_RUNS[@]}" >&2
    exit 1
fi

echo "All inference runs completed."
echo "Results: $OUTPUT_ROOT"
