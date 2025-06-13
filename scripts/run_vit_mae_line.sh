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
            trainer.progress_bar_refresh_rate=1
            trainer.val_check_interval=1.0 
            trainer.limit_val_batches=0"
    else
        pro='vit_downstream_lstm'
        config_debug=""
    fi
    exp=$model
    config_base="project_name=$pro experiment_name=$exp task=LineSpecDetec"
    config_data_common="data.dataloader.num_workers=10"
    # 指定数据位置的配置文件
    if [ $data == 'ssl_line_dataset' ]; then
        config_data_common="$config_data_common"
        config_data1="data/dataset=line_dataset
                     $config_data_common 
                     data.dataset.ground_truths=[/workplace/exp_lite/data/ssl_line_spec/ssl_simulate_line_v2.txt]
                     data.dataset.sample_rate=5000
                     sample_rate=5000
                     data.dataloader.batch_size=128"
    else
        echo invalid dataset: $data
        exit 1
    fi
    
    if [ $model == 'mae_vit_lstm' ]; then
        config_model_common="model=mae_vit_lstm model.mae_vit_img_size=[150,256] 
                      model.mae_vit_patch_size=[1,256] model.fre_num=256 model.time_length=150 
                      model.mae_vit_mask_ratio=0.5 model.mae_vit_mask_type=time 
                      model.mae_vit_embed_dim=768 model.mae_vit_depth=8 model.mae_vit_num_heads=12 
                      model.mae_vit_decoder_embed_dim=256 model.mae_vit_decoder_depth=4 model.mae_vit_decoder_num_heads=8 
                      model.mae_vit_mlp_ratio=4.0
                      model.mae_vit_norm_pix_loss=False
                      model.mae_vit_use_cls_token=False
                      model.mae_vit_use_2d_dec_pos_embed=False
                      model.spec_pre_emphasis=True
                      model.spec_sample_rate=5000
                      model.lstm_num_layers=2
                      model.lstm_dropout=0.5"
        config_model1="$config_model_common model.flip=True model.stage=downstream"
    else
        echo invalid model: $model
        exit 1
    fi

    one_epoch=10 ## 34 step one epoch 2000 sample 64 batchsize
    if [ $lrconfig == 'cycv1' ]; then
        half_cycle=$((one_epoch*2))
        cycle_num=5
        config_optim1="optim/algo=adamw optim.algo.weight_decay=1e-4 optim/schedule=cyclic
            optim.schedule.scheduler.step_size_up=$half_cycle
            optim.schedule.scheduler.step_size_down=$half_cycle"
        one_cycle=$((half_cycle*2))
    elif [ $lrconfig == 'constant' ]; then
        config_optim1="optim/algo=adam optim.algo.weight_decay=1e-4 optim.algo.lr=1e-3
                       optim/schedule=constant"
    fi

    mod=${data}_${lrconfig}
    config_train="trainer.max_steps=$((one_cycle*cycle_num))
        callback.checkpoint.every_n_train_steps=$((one_cycle))
        callback.checkpoint.save_top_k=5
        trainer.val_check_interval=1.0 trainer.limit_val_batches=1.0
        trainer.detect_anomaly=false trainer.sync_batchnorm=false
        trainer.progress_bar_refresh_rate=10
        mod=$mod gpus=$gpu_num trainer.precision=16 git_commit=$commit" 
    work_dir=$PWD/log/$pro/$exp/$mod
    path=$work_dir/train/lightning_logs
    
    config_stage1="$config_base $config_data1 $config_model1 $config_optim1 $config_train resume=False
                    checkpoint=/workplace/exp_lite/log/ssl_mix_dataset_0515/mae_vit/ssl_line_dataset_cycv1/train/lightning_logs/version_1/checkpoints/global_step=119.0-train_loss=0.008.ckpt"
    export CUDA_VISIBLE_DEVICES=0,1
    if [ $option == 'train' -o $option == 'debug' ]; then
        python train.py $config_stage1 $config_debug
    fi
}
# bash ./scripts/run_vit_mae_line.sh train 1 ssl_line_dataset mae_vit cycv1
run $option $gpu_num $data $model $lrconfig
