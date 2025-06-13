#!/bin/bash
# set -euxo pipefail
# set +x

# source scripts/path_data.sh
# source scripts/ga24/func_base.sh

option=$1
gpu_num=$2
model=$3

function run() {
    option=$1
    gpu_num=$2
    model=$3
    echo $option
    if [ $option == 'debug' ]; then
        pro=debug
    else
        pro=ga24
        config_debug=""
    fi
    if [ $gpu_num == 4 ]; then
        bs1=64
        bs2=8
        ga_ft=8
    fi
    exp=$model
    config_base="project_name=$pro experiment_name=$exp task=classification"
    if [ $model == 'FLDNet' ]; then
        config_model="model=FLDNet"
    else
        echo invalid model: $model
        exit 1
    fi

    mod=${data}_${lrconfig}

    work_dir=$PWD/log/$pro/$exp/$mod
    path=$work_dir/train/lightning_logs
    config_stage1="$config_base $config_data $config_model"
    
    export CUDA_VISIBLE_DEVICES=5
    python debug.py $config_stage1 $config_debug
}

# extract_train_embedding()

run $option $gpu_num $model