#!/bin/bash
# set -euxo pipefail
# set +x

# source scripts/path_data.sh
# source scripts/ga24/func_base.sh

model=$1
pro=$2
version_idx=$3
cuda_idx=$4
check_point_path=$5
frame_num=$6 ## train frame num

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
    check_point_path=${10}
    plot=${11:-False}
    visualize_features=${12:-False}
    infer_mode=${13:-full} # random_subset full
    sample_count=${14:-10}
    sample_seed=${15:-123}
    sample_vis_dir=${16:-"/workplace/exp_lite/png/vis/"}
    echo $model
    echo $infer_mode
    echo $check_point_path
    exp=$model
    local_norm=False
    batch_size=32
    config_base="project_name=$pro experiment_name=$exp task=classification"
    if [ $model == 'FLDNet' ]; then
        config_model="model=FLDNet model.model_type=FLDNet model.ls_loss_weight=0.1
                      model.freq_num=256 model.is_random_length_train=$random_length
                      model.is_add_vit=False"
    elif [ $model == 'DualFLDNet' ]; then
        config_model="model=FLDNet model.model_type=DualBranchFLDNet model.upsampletype=carafe
                      model.swin_img_size=[$segment_length,256] model.ls_loss_weight=0.1
                      model.frame_num_max=$segment_length model.freq_num=256 model.is_random_length_train=$random_length
                      model.is_add_vit=False"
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

    modelname=$(basename "$check_point_path" .ckpt)
    echo "$modelname"   # 输出：a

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
    
    # /workplace/exp_lite/model/mix_real/version_10/checkpoints/model1.ckpt
    # /data/home/huangxian/exp_lite/
    # /workplace/exp_lite/log/0913_FLDNet-onlineger-lr1e-31e-6-outdim512-dropout0.5-framelength64/FLDNet/line_dataset_cycv1/train/lightning_logs/version_10/checkpoints/model4.ckpt
    # /workplace/exp_lite/log/1105_FLDNet-onlineger-lr1e-31e-6-outdim512-dropout0.5-framelength256/FLDNet/line_dataset_cycv1/train/lightning_logs/version_13/checkpoints/model_512.ckpt
    # /workplace/exp_lite/log/1106_FLDNet-onlineger-lr1e-31e-6-outdim512-dropout0.5-framelength256/FLDNet/line_dataset_cycv1/train/lightning_logs/version_10/checkpoints/model_randomlength.ckpt
    config_stage1="$config_base $config_data $config_model
                   batch_size=$batch_size
                   checkpoint=$check_point_path
                   testlist=$testlist
                   test_type=$test_type
                   segment_length=$segment_length
                   prediction=$prediction
                   logits_save_path=$logits_save_path
                   gpu_num=$gpu_num
                   gpu_id=0
                   plot=$plot
                   visualize_features=$visualize_features
                   th=$th
                   +infer_mode=$infer_mode
                   +sample_count=$sample_count
                   +sample_seed=$sample_seed
                   +sample_vis_dir=$sample_vis_dir
                   "
    export CUDA_VISIBLE_DEVICES=$cuda_idx
    python specline_inference.py $config_stage1
}

### top define
dataset_dir="simulate_data_test_frame$frame_num"
dataset_dir1="simulate_data_test_frame512"
dataset_dir4="simulate_data_test_frame256"
dataset_dir2="simulate_data_test_frame128"
dataset_dir3="simulate_data_test_frame64"
version="version_$version_idx"
th=0.9

# ### test single for visual feature
# filename="snr_-26_val"

# run $model $pro $filename $version $th $dataset_dir $cuda_idx $frame_num norandom_length $check_point_path

# bash ./scripts/spec_line_inference.sh DualFLDNet 1228_FLDNet-DualFLDNet-lr4e-31e-6-outdim512-dropout0.5-framelength256-online_ger 25 1 /workplace/exp_lite/log/1228_FLDNet-DualFLDNet-lr4e-31e-6-outdim512-dropout0.5-framelength256-online_ger/FLDNet/line_dataset_cycv1/train/lightning_logs/version_25/checkpoints/model_256_dual.ckpt 256
# bash ./scripts/spec_line_inference.sh FLDNet 1229_FLDNet-FLDNet-lr1e-4-1e-6-outdim512-dropout0.5-framelength256-online_ger 11 1 /workplace/exp_lite/log/1229_FLDNet-FLDNet-lr1e-4-1e-6-outdim512-dropout0.5-framelength256-online_ger/FLDNet/line_dataset_cycv1/train/lightning_logs/version_11/checkpoints/model_256_FLDNet_02.ckpt 256

### test total
filename_list=("snr_-10_val" "snr_-12_val" "snr_-14_val" "snr_-16_val" "snr_-18_val" "snr_-20_val" "snr_-22_val" "snr_-24_val" "snr_-26_val" "snr_-28_val")
list_length=${#filename_list[@]}
index=0
while [ $index -lt $list_length ]; do
  filename="${filename_list[$index]}"
  echo $filename
  run $model $pro $filename $version $th $dataset_dir1 $cuda_idx 512 norandom_length $check_point_path
  run $model $pro $filename $version $th $dataset_dir2 $cuda_idx 128 norandom_length $check_point_path
  run $model $pro $filename $version $th $dataset_dir3 $cuda_idx 64 norandom_length $check_point_path
  run $model $pro $filename $version $th $dataset_dir4 $cuda_idx 256 norandom_length $check_point_path
  index=$((index + 1))
done

# 0913_FLDNet-onlineger-lr1e-31e-6-outdim512-dropout0.5-framelength64
# bash ./scripts/spec_line_inference.sh FLDNet 1105_FLDNet-onlineger-lr1e-31e-6-outdim512-dropout0.5-framelength256 22 1
