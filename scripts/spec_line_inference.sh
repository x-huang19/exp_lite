#!/bin/bash
# set -euxo pipefail
# set +x

# source scripts/path_data.sh
# source scripts/ga24/func_base.sh

model=$1
pro=$2
version_idx=$3
cuda_idx=$4

function run() 
{
    model=$1
    pro=$2
    filename=$3
    version=$4
    th=$5
    dataset_dir=$6
    cuda_idx=$7
    segment_length=$8
    test_type=$9
    echo $model
    exp=$model
    local_norm=False
    local_norm=False
    local_loss=False
    focal_loss=False
    frame_num=64
    mask_balanced_loss=False
    batch_size=64
    modelpath="/workplace/exp_lite/log/1114_FLDNet-lr4e-31e-6-outdim512-dropout0.5-framelength64-online_ger/FLDNet/line_dataset_cycv1/train/lightning_logs/version_5/checkpoints/model_frame64_wovit.ckpt"
    # /workplace/exp_lite/log/1114_FLDNet-lr4e-31e-6-outdim512-dropout0.5-framelength64-online_ger-add_vit/FLDNet/line_dataset_cycv1/train/lightning_logs/version_5/checkpoints/model_frame64_vit.ckpt
    # /workplace/exp_lite/log/1005_FLDNet-lr3e-31e-6-outdim512-dropout0.5-framelength64-online_mixnoise-online_mixnoise/FLDNet/line_dataset_cycv1/train/lightning_logs/version_12/checkpoints/model_mixnoise.ckpt
    # /workplace/exp_lite/log/1004_FLDNet-lr3e-31e-6-outdim512-dropout0.5-framelength64-online_ger/FLDNet/line_dataset_cycv1/train/lightning_logs/version_24/checkpoints/model_whitenoise.ckpt
    # /workplace/exp_lite/log/1004_FLDNet-lr3e-31e-6-outdim512-dropout0.5-framelength64-online_ger-jtcnoise/FLDNet/line_dataset_cycv1/train/lightning_logs/version_10/checkpoints/model_jtcnoise.ckpt
    config_base="project_name=$pro experiment_name=$exp task=classification"
    if [ $model == 'FLDNet' ]; then
        config_model="model=FLDNet model.use_ls_loss=$local_loss 
                      model.frame_num_max=$frame_num model.ls_loss_weight=0.1 model.use_focal_loss=$focal_loss 
                      model.use_mask_balance_loss=$mask_balanced_loss model.is_add_vit=False"
    elif [ $model == 'LineSpecDetec' ]; then
        config_model="model=LineSpecDetec 
                      model.frame_num=64 model.freq_num=256
                      model.frame_num_val=$segment_length
                      model.batch_size=$batch_size model.use_ConsistencyLoss=False
                      model.use_local_loss=True model.local_norm=$local_norm
                      model.Transformer_hidden_dim=512 model.Transformer_input_dim=512
                      model.Transformer_dropout=0.3"
    elif [ $model == 'FLDNet_transformer' ]; then
        config_model="model=FLDNet_transformer
                      model.frame_num_max=$frame_num model.freq_num=256
                      model.use_ls_loss=$local_loss model.ls_loss_weight=0.05
                      model.Transformer_hidden_dim=256
                      model.Transformer_dropout=0.5" 
    elif [ $model == 'FLDNet_lstm' ]; then
        config_model="model=FLDNet_lstm
                      model.frame_num_max=$frame_num model.freq_num=256
                      model.use_ls_loss=$local_loss model.ls_loss_weight=0.1
                      model.lstm_feature_size=256
                      model.lstm_hidden_size=512
                      model.lstm_dropout=$dropout"
    else
        echo invalid model: $model
        exit 1
    fi
    mod="line_dataset_cycv1"
    path="$PWD/log/$pro/$exp/$mod/train/lightning_logs"

    testlist=$PWD/data/$dataset_dir/$filename.txt
    modelname=$pro

    if [ "$test_type" == "random_length" ]; then
        prediction=$PWD/result/$pro/$dataset_dir/$version/$test_type/$modelname/$filename
    else
        prediction=$PWD/result/$pro/$dataset_dir/$version/$test_type/$segment_length/$modelname/$filename
    fi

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
                   checkpoint=$modelpath
                   testlist=$testlist
                   test_type=$test_type
                   segment_length=$segment_length
                   prediction=$prediction
                   logits_save_path=$logits_save_path
                   gpu_num=$gpu_num
                   gpu_id=0
                   plot=True
                   th=$th
                   "
    export CUDA_VISIBLE_DEVICES=0
    python specline_inference.py $config_stage1
}

## jtc note dataset
# dataset_dir="jtc_line_spec"
# filename="jtc_line_0923_strong"
# th=0.5
# run $model $pro $filename 1 $th $dataset_dir $cuda_idx 64 norandom_length

dataset_dir1="simulate_data_train_add_freqshfit_whitenoise_frame64"
dataset_dir2="simulate_data_train_add_freqshfit_whitenoise_frame256"
# simulate_data_train_only_intermittency
version="version_$version_idx"
th=0.5
#  "snr_-22_val" "snr_-24_val" "snr_-26_val"
filename_list=("snr_-10_val" "snr_-12_val" "snr_-14_val" "snr_-16_val" "snr_-18_val" "snr_-20_val" "snr_-22_val" "snr_-24_val" "snr_-26_val" "snr_-28_val")
# filename_list=("snr_--10_val" "snr_--12_val" "snr_--14_val" "snr_--16_val" "snr_--18_val" "snr_--20_val" "snr_--22_val" "snr_--24_val" "snr_--26_val")
list_length=${#filename_list[@]}
index=0
while [ $index -lt $list_length ]; do
  filename="${filename_list[$index]}"
  echo $filename
#   run $model $pro $filename $version $th $dataset_dir $cuda_idx 32 norandom_length
  run $model $pro $filename $version $th $dataset_dir1 $cuda_idx 64 norandom_length
#   run $model $pro $filename $version $th $dataset_dir $cuda_idx 128 norandom_length
#   run $model $pro $filename $version $th $dataset_dir $cuda_idx 64 random_length
  index=$((index + 1))
done

# bash ./scripts/spec_line_inference.sh FLDNet 0619_mixlowsnr_onlineger_lr1e-31e-6_outdim512_0.1dropout_FLDNet 22 1
