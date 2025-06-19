#!/bin/bash
# set -euxo pipefail
# set +x

# source scripts/path_data.sh
# source scripts/ga24/func_base.sh

model=$1

function run() {
    model=$1
    pro=$2
    filename=$3
    version=$4
    th=$5
    dataset_dir=$6
    echo $model
    exp=$model
    local_norm=False
    test_type=random_length
    batch_size=32
    config_base="project_name=$pro experiment_name=$exp task=classification"
    if [ $model == 'FLDNet' ]; then
        config_model="model=FLDNet model.spec_norm=True"
    elif [ $model == 'LineSpecDetec' ]; then
        config_model="model=LineSpecDetec 
                      model.frame_num=64 model.freq_num=256
                      model.frame_num_val=64
                      model.batch_size=$batch_size model.use_ConsistencyLoss=False
                      model.use_local_loss=True model.local_norm=$local_norm
                      model.Transformer_hidden_dim=512 model.Transformer_input_dim=512
                      model.Transformer_dropout=0.3"
    else
        echo invalid model: $model
        exit 1
    fi
    mod="line_dataset_cycv1"
    path="$PWD/log/$pro/$exp/$mod/train/lightning_logs"

    testlist=$PWD/data/$dataset_dir/$filename.txt
    modelname="last.ckpt"

    prediction=$PWD/result/$pro/$dataset_dir/$version/$filename/$modelname
    logits_save_path=$PWD/spec_line_logtis/$version/$filename/$modelname

    if [ ! -d "$prediction" ]; then
    # 如果不存在，则创建文件夹
        mkdir -p "$prediction"
        echo "文件夹已创建: $prediction"
    else
        echo "文件夹已存在: $prediction"
    fi

#    if [ ! -d "$logits_save_path" ]; then
#    # 如果不存在，则创建文件夹
#        mkdir -p "$logits_save_path"
#        echo "文件夹已创建: $logits_save_path"
#    else
#        echo "文件夹已存在: $logits_save_path"
#    fi

    config_stage1="$config_base $config_data $config_model
                   batch_size=$batch_size
                   checkpoint=$path/$version/checkpoints/$modelname
                   testlist=$testlist
                   test_type=$test_type
                   prediction=$prediction
                   logits_save_path=$logits_save_path
                   gpu_num=$gpu_num
                   gpu_id=0
                   plot=True
                   th=$th
                   "
    export CUDA_VISIBLE_DEVICES=1
    python specline_inference.py $config_stage1
}
pro="0617_mixlowsnr_onlineger_lr1e-31e-6_outdim512_0.1dropout_randomlength_localloss0.3"
dataset_dir="simulate_data_train_only_intermittency"
# dataset_dir="simulate_data_add_freqshift"
version='version_32'
th=0.5

filename_list=("snr_-10_val" "snr_-12_val" "snr_-14_val" "snr_-16_val" "snr_-18_val" "snr_-20_val" "snr_-22_val" "snr_-24_val" "snr_-26_val")
# filename_list=("snr_--10_val" "snr_--12_val" "snr_--14_val" "snr_--16_val" "snr_--18_val" "snr_--20_val" "snr_--22_val" "snr_--24_val" "snr_--26_val")
list_length=${#filename_list[@]}
index=0
while [ $index -lt $list_length ]; do
  filename="${filename_list[$index]}"
  echo $filename
  run $model $pro $filename $version $th $dataset_dir
  index=$((index + 1))
done
