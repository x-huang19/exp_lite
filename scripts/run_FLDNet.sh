#!/bin/bash
# set -euxo pipefail
# set +x

# source scripts/path_data.sh
# source scripts/ga24/func_base.sh

option=$1
gpu_num=$2
data=$3
model=$4
lrconfig=$5

function run() {
    option=$1
    gpu_num=$2
    data=$3
    model=$4
    lrconfig=$5
    echo $option
    if [ $option == 'debug' ]; then
        pro=debug
        config_debug="gpus=1 trainer.max_epochs=1 
            trainer.limit_train_batches=10
            trainer.progress_bar_refresh_rate=1
            trainer.val_check_interval=1.0 
            trainer.limit_val_batches=0"
    else
        pro='line_simulate_mixtraining'
        config_debug=""
    fi
    exp=$model
    config_base="project_name=$pro experiment_name=$exp task=LineSpecDetecLSTM"
    config_data_common="data.dataloader.num_workers=10"
    # 指定数据位置的配置文件
    if [ $data == 'line_dataset' ]; then
        config_data_common="$config_data_common"
        
        config_data1="data/dataset=line_dataset
                     $config_data_common
                     data.dataset.sample_rate=2000
                     data.dataset.has_valid=True
                     sample_rate=2000
                     data.dataloader.batch_size=$batch_size"
    else
        echo invalid dataset: $data
        exit 1
    fi
    
    if [ $model == 'FLDNet' ]; then
        config_model="model=FLDNet
                      model.spec_sample_rate=2000
                      model.spec_frame_length=1000
                      model.spec_frame_shift=1000
                      model.spec_n_fft=2000
                      model.spec_norm=minmax
                      model.spec_low_cut=0
                      model.spec_high_cut=256"
    else
        echo invalid model: $model
        exit 1
    fi

    if [ $lrconfig == 'cycv1' ]; then
        half_cycle=$((one_epoch*4))
        cycle_num=3
        config_optim1="optim/algo=adamw optim.algo.weight_decay=1e-4 optim/schedule=cyclic
            optim.schedule.scheduler.step_size_up=$half_cycle
            optim.schedule.scheduler.step_size_down=$half_cycle"
        one_cycle=$((half_cycle*2))
    elif [ $lrconfig == 'constant' ]; then
        config_optim1="optim/algo=adam optim.algo.weight_decay=1e-4 optim.algo.lr=1e-3
                       optim/schedule=constant"
    fi

    mod=${data}_${lrconfig}
    config_train="trainer.max_epochs=2
        callback.checkpoint.every_n_epochs=5
        callback.checkpoint.save_top_k=5
        trainer.val_check_interval=1.0 trainer.limit_val_batches=1.0
        trainer.detect_anomaly=false trainer.sync_batchnorm=false
        trainer.progress_bar_refresh_rate=10
        mod=$mod gpus=$gpu_num trainer.precision=32 git_commit=$commit" 
    work_dir=$PWD/log/$pro/$exp/$mod
    path=$work_dir/train/lightning_logs
    
    config_stage1="$config_base $config_data1 $config_model $config_optim1 $config_train
                     resume=False"
    export CUDA_VISIBLE_DEVICES=0,1,2,3
    if [ $option == 'train' -o $option == 'debug' ]; then
        python train.py $config_stage1 $config_debug logdir=$path version=version_0
    fi
}
# bash ./scripts/run_FLDNet.sh train 4 line_dataset FLDNet constant
run $option $gpu_num $data $model $lrconfig
