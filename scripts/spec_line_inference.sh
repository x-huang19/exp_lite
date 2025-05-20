#!/bin/bash
# set -euxo pipefail
# set +x

# source scripts/path_data.sh
# source scripts/ga24/func_base.sh

option=$1
gpu_num=$2
model=$3

function run() {
    model=$1
    echo $model
    exp=$model
    config_base="project_name=$pro experiment_name=$exp task=classification"
    if [ $model == 'FLDNet' ]; then
        config_model="model=FLDNet model.spec_norm=True"
    else
        echo invalid model: $model
        exit 1
    fi
    pro="line_simulate_mixtraining"
    mod="line_dataset_constant"
    path="$PWD/log/$pro/$exp/$mod/train/lightning_logs"
    filename="snr_-24dB_val"
    testlist=$PWD/data/specline/$filename.txt
    modelname="last.ckpt"
    version='version_27'
    prediction=$PWD/result/$version/$filename/$modelname
    logits_save_path=$PWD/spec_line_logtis/$version/$filename/$modelname

    if [ ! -d "$prediction" ]; then
    # 如果不存在，则创建文件夹
        mkdir -p "$prediction"
        echo "文件夹已创建: $prediction"
    else
        echo "文件夹已存在: $prediction"
    fi

    if [ ! -d "$logits_save_path" ]; then
    # 如果不存在，则创建文件夹
        mkdir -p "$logits_save_path"
        echo "文件夹已创建: $logits_save_path"
    else
        echo "文件夹已存在: $logits_save_path"
    fi

    config_stage1="$config_base $config_data $config_model
                   checkpoint=$path/lightning_logs/$version/checkpoints/$modelname
                   testlist=$testlist
                   prediction=$prediction
                   logits_save_path=$logits_save_path
                   gpu_num=$gpu_num
                   gpu_id=0
                   plot=True
                   th=0.5
                   "
    export CUDA_VISIBLE_DEVICES=0,1
    python specline_inference.py $config_stage1
}

run $model