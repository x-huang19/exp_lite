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
    online=False
    local_norm=False
    echo $option
    if [ $option == 'debug' ]; then
        pro=debug
        config_debug="gpus=1 trainer.max_epochs=1 
            trainer.limit_train_batches=2
            trainer.progress_bar_refresh_rate=1
            trainer.val_check_interval=1.0 
            trainer.limit_val_batches=1"
    else
        pro="0613_offline_lr1e-3_outdim512"
        config_debug=""
    fi
    exp=$model
    config_base="project_name=$pro experiment_name=$exp task=LineSpecDetec"
    config_data_common="data.dataloader.num_workers=10
                        data/pipeline=default_serial_spec
                        "
    batch_size=32
    # 指定数据位置的配置文件
    if [ $data == 'line_dataset' ]; then
        config_data_common="$config_data_common"

        config_data1="data/dataset=line_dataset
                     $config_data_common
                     data.dataset.sample_rate=2000
                     data.dataset.has_valid=True
                     data.dataset.name_val=[simulate_line_test]
                     data.dataset.ground_truths_val=[/workplace/exp_lite/data/simulate_line_test/snr_mixed_all.txt]
                     data.dataset.name=[ssl_simulate_line]
                     data.dataset.ground_truths=[/workplace/exp_lite/data/simulate_line/snr_16.txt]
                     data.dataset.Online=$online
                     sample_rate=2000
                     data.dataloader.batch_size=$batch_size"

        config_data2="data/dataset=ssl_line_dataset
                     $config_data_common
                     data.dataset.sample_rate=5000
                     data.dataloader.batch_size=$batch_size
                     sample_rate=5000"

    else
        echo invalid dataset: $data
        exit 1
    fi
    
    if [ $model == 'Conv1DEncoderDecoder' ]; then
        config_model="model=conv1d_encoder_decoder
                      model.frame_num=32
                      model.freq_num=300"
    elif [ $model == 'LineSpecDetec' ]; then
        config_model="model=LineSpecDetec 
                      model.frame_num=64 model.freq_num=256
                      model.batch_size=$batch_size model.use_ConsistencyLoss=False
                      model.use_local_loss=False model.local_norm=$local_norm
                      model.Transformer_hidden_dim=512 model.Transformer_input_dim=512
                      model.Transformer_dropout=0.5"
    else
        echo invalid model: $model
        exit 1
    fi

    one_epoch=200
    if [ $lrconfig == 'cycv1' ]; then
        half_cycle=$((one_epoch*2))
        cycle_num=15
        config_optim1="optim/algo=adamw optim.algo.weight_decay=1e-4 optim/schedule=cyclic
            optim.schedule.scheduler.step_size_up=$half_cycle
            optim.schedule.scheduler.step_size_down=$half_cycle
            optim.schedule.scheduler.max_lr=1e-3 optim.schedule.scheduler.base_lr=1e-7"
        one_cycle=$((half_cycle*2))

    elif [ $lrconfig == 'constant' ]; then
        config_optim1="optim/algo=adam optim.algo.weight_decay=1e-4 optim.algo.lr=1e-3
                       optim/schedule=constant "
    else
        echo invalid lrconfig: $lrconfig
        exit 1
    fi

    mod=${data}_${lrconfig}
    config_train_common="
        callback.checkpoint.every_n_train_steps=$((one_cycle))
        callback.checkpoint.save_top_k=5
        trainer.detect_anomaly=false trainer.sync_batchnorm=false
        trainer.progress_bar_refresh_rate=10
        mod=$mod gpus=$gpu_num trainer.precision=16 git_commit=$commit"
    work_dir=$PWD/log/$pro/$exp/$mod
    path=$work_dir/train/lightning_logs
    
    config_stage1="$config_base $config_data1 $config_model $config_optim1 $config_train_common
                    mix_train=False
                    train_type=$online
                    trainer.max_steps=null
                    trainer.limit_val_batches=1
                    trainer.check_val_every_n_epoch=1
                    resume=False
                    model.spec_sample_rate=2000
                    model.spec_n_fft=2000
                    callback.checkpoint.every_n_train_steps=$one_epoch
                    callback.checkpoint.save_last=True
                    label_exist=True" # simulate

    config_stage2="$config_base $config_data2 $config_model $config_optim1 $config_train_common
                    resume=False checkpoint=$path/version_0/checkpoints/last.ckpt
                    model.spec_sample_rate=5000
                    model.spec_n_fft=5000
                    trainer.max_steps=$((one_cycle*cycle_num))
                    label_exist=False"

    export CUDA_VISIBLE_DEVICES=0,1
    if [ $option == 'train' -o $option == 'debug' ]; then
        python train.py $config_stage1 $config_debug
        # python train.py $config_stage2 $config_debug
    fi
}
# bash ./scripts/run_line_spec.sh train 1 line_dataset Conv1DEncoderDecoder cycv1
# bash ./scripts/run_line_spec_v2.sh train 1 line_dataset LineSpecDetec cycv1
run $option $gpu_num $data $model $lrconfig
