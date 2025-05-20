#!/bin/bash
# set -euxo pipefail

set +x

# source scripts/path_data.sh
# source scripts/ga24/func_base.sh

option=$1
gpu_num=$2
data=$3
model=$4
lrconfig=$5

function eva_one() {
    ckpt=$1
    embedding_enroll=$2
    embedding_test=$3
    post_option=$4

    CMD_EXT="python extract.py"
    CMD_EVAL="python eval_sr.py"
    config_enroll="$config_eval_enroll checkpoint=$ckpt"
    config_test="$config_eval_test checkpoint=$ckpt"
    if [ ! -f ${embedding_enroll}.scp ]; then
        for id in `seq 0 1`; do
            $CMD_EXT $config_enroll embedding=${embedding_enroll}_$id gpu_num=2 gpu_id=$id wavdur=-1 &
        done
        wait
        extract_post_processing_86 $embedding_enroll 2 $post_option
    fi
    if [ ! -f ${embedding_test}.scp ]; then
        for id in `seq 0 1`; do
            $CMD_EXT $config_test embedding=${embedding_test}_$id gpu_num=2 gpu_id=$id wavdur=-1 &
        done
        wait
        extract_post_processing_86 $embedding_test 2 $post_option
    fi
    $CMD_EVAL cos $cnt_list $weight_list --enroll ${embedding_enroll}.scp --test ${embedding_test}.scp

}

function eva_last() {
    log=$1

    mkdir -p $work_dir/eval
    ckpt=$path/version_$log/checkpoints/last.ckpt
    embedding_enroll=$work_dir/eval/${eval_set}_embedding_enroll_log${log}_last
    embedding_test=$work_dir/eval/${eval_set}_embedding_test_log${log}_last
    eva_one $ckpt $embedding_enroll $embedding_test $eval_set
}

function eva_mid() {
    local log=$1
    local start=$2
    local interval=$3
    local stop=$4

    mkdir -p $work_dir/eval
    eps=($(find $path/version_$log/checkpoints/epoch* | awk -F[=.] '{print $(NF-3)}' | sort -n))
    sts=($(find $path/version_$log/checkpoints/epoch* | awk -F[=.] '{print $(NF-1)}' | sort -n))
    nsts=($(find $path/version_$log/checkpoints/epoch* | awk -F[=.] '{print $(NF-1)/1000}' | sort -n))
    for i in $(seq $start $interval $stop); do
        ep=${eps[$i]}
        st=${sts[$i]}
        nst=${nsts[$i]}
        ckpt="$path/version_$log/checkpoints/epoch\=${ep}.step\=${st}.ckpt"
        embedding_enroll=$work_dir/eval/${eval_set}_embedding_enroll_log${log}_${nst}k
        embedding_test=$work_dir/eval/${eval_set}_embedding_test_log${log}_${nst}k
        eva_one "$ckpt" $embedding_enroll $embedding_test $eval_set
    done
}

function extract_train_embedding() {
    log=$1
    CMD_EXT="python extract.py"

    mkdir -p $work_dir/eval
    embedding=$work_dir/eval/${train_set}_embedding_log${log}_last
    ckpt=$path/version_$log/checkpoints/last.ckpt
    # ckpt=$path/version_$log/checkpoints/epoch_0.step_8000.ckpt
    config_ext="$config_ext_train checkpoint=$ckpt"

    if [ ! -f ${embedding}.scp ]; then
        for id in `seq 0 1`; do
            $CMD_EXT $config_ext embedding=${embedding}_$id gpu_num=2 gpu_id=$id wavdur=-1 &
        done
        wait
        extract_post_processing $embedding 2
    fi
}

function plda_backend() {
    log_version=$1

    local eval_dir=$work_dir/eval
    local train_scp=$eval_dir/${train_set}_embedding_log${log_version}_last.scp
    local enroll_scp=$eval_dir/${eval_set}_embedding_enroll_log${log_version}_last.scp
    local test_scp=$eval_dir/${eval_set}_embedding_test_log${log_version}_last.scp
    local score_cos=$eval_dir/${eval_set}_score_log${log_version}_last_kaldi_cos_${train_set}
    local score_submean_cos=$eval_dir/${eval_set}_score_log${log_version}_last_submean_cos_${train_set}
    local score_lda_cos=$eval_dir/${eval_set}_score_log${log_version}_last_lda_cos_${train_set}
    local score_plda=$eval_dir/${eval_set}_score_log${log_version}_last_plda_${train_set}

    
    local mean_vec=$eval_dir/${train_set}_log${log_version}_last_mean
    local lda_model=$eval_dir/${train_set}_log${log_version}_last_lda
    local plda_model=$eval_dir/${train_set}_log${log_version}_last_plda

    if  [ ! -f $mean_vec ]; then
        echo compute mean_vec: $mean_vec
        compute_mean $eval_dir/log $train_scp $mean_vec
    else 
        echo mean_vec exists: $mean_vec
    fi 
    if [ ! -f $lda_model ]; then
        echo train lda_model: $lda_model
        compute_lda $eval_dir/log $train_scp $utt2spk 150 $lda_model
    else
        echo lda_model exists: $lda_model
    fi 
    if [ ! -f $plda_model ]; then 
        echo train plda_model: $plda_model
        compute_plda $eval_dir/log $train_scp $spk2utt $lda_model $plda_model
    else
        echo plda_model exists: $plda_model
    fi
    

    if [ ! -f $score_cos ]; then
        eval_kaldi_cos $eval_dir/log $enroll_scp $test_scp $trials $score_cos
    fi 
    if [ ! -f $score_submean_cos ]; then
        eval_submean_cos $eval_dir/log $mean_vec $enroll_scp $test_scp $trials $score_submean_cos
    fi 
    if [ ! -f $score_lda_cos ]; then 
        eval_lda_cos $eval_dir/log $mean_vec $lda_model $enroll_scp $test_scp $trials $score_lda_cos
    fi
    if [ ! -f $score_plda ]; then 
        eval_plda $eval_dir/log $mean_vec $lda_model $plda_model $enroll_scp $test_scp $trials $score_plda $num_utts
    fi
    python eval_sr.py plda $cnt_list $weight_list --fscore $score_cos
    python eval_sr.py plda $cnt_list $weight_list --fscore $score_submean_cos
    python eval_sr.py plda $cnt_list $weight_list --fscore $score_lda_cos
    python eval_sr.py plda $cnt_list $weight_list --fscore $score_plda
}

function run() {
    option=$1
    gpu_num=$2
    data=$3
    model=$4
    lrconfig=$5
    commit=$(git log -1 --pretty=format:'%H')
    echo $option
    if [ $option == 'debug' ]; then
        pro=debug
        config_debug="gpus=1 trainer.max_epochs=1 
            trainer.limit_train_batches=10
            trainer.progress_bar_refresh_rate=1
            trainer.val_check_interval=1.0 
            trainer.limit_val_batches=0"
    else
        pro=ga24
        config_debug=""
    fi
    if [ $gpu_num == 1 ]; then
        bs1=32
        bs2=8
        ga_ft=8
    fi
    exp=$model
    config_base="project_name=$pro experiment_name=$exp task=classification"
    config_data_common="data/pipeline=default_serial_8k
        data.dataloader.num_workers=10 data.dataset.valid_wav_len=16"
    valid_path=/huangxian/cds/data/voxceleb/vox1/test/wav
    valid_trial=/huangxian/cds/exp_lite/data/voxeval/trials_vox1o_clean

    # 指定数据位置的配置文件
    if [ $data == 'vox2dev' ]; then
        config_data_common="$config_data_common trials=$valid_trial
            data.dataset.valid_datafolder=$valid_path"
        config_data="data/dataset=vox2dev $config_data_common 
            data.dataset.min_dur=3 data.dataloader.batch_size=$bs1"
        config_data_ft="data/dataset=vox2dev $config_data_common
            data.dataset.min_dur=12 data.dataloader.batch_size=$bs2"
        # 4596432 samples
        one_epoch=18000
    elif [ $data == 'ctsxjswgagix3' ]; then
        config_data_common="$config_data_common trials=$valid_trial
            data.dataset.valid_datafolder=$valid_path"
        config_data="data/dataset=ctsxjswgagix3_test86 $config_data_common 
            data.dataset.min_dur=3 data.dataloader.batch_size=$bs1"
        config_data_ft="data/dataset=ctsxjswgagi_test86 $config_data_common
            data.dataset.min_dur=12 data.dataloader.batch_size=$bs2"
        # 5347503 samples 
        one_epoch=21000
    else
        echo invalid dataset: $data
        exit 1
    fi
    eval_sets=('test86')
    # eval_sets=('sre16_dev')
    # eval_sets=('test86_sr' 'sre16_dev' 'sre18_dev' 'sre16_eval' 'sre18_eval')
    # eval_sets=('test86_sr' 'sre16_dev' 'sre18_dev' 'sre16_eval' 'sre18_eval' 'ga100v1')
    
    config_feat="model.mel_sample_rate=8000 model.mel_num_bins=40 model.mel_high_cut=4000"
    config_feat_80d="model.mel_sample_rate=8000 model.mel_num_bins=80 model.mel_high_cut=4000"
    config_circle="model.circle_subcenter_k=3 model.circle_intertop_k=5 
        model.circle_intertop_margin=0.06"

    if [ $model == 'resnetdf255' ]; then
        config_model="model=resnet_circle $config_feat $config_circle
            model.resnet_blocks=BottleneckDf
            model.resnet_channel_num=[32,64,128,256] 
            model.resnet_layer_num=[3,6,72,3]"
    elif [ $model == 'resnetdfca101' ]; then
        config_model="model=resnet_circle $config_feat $config_circle
            model.resnet_blocks=[BottleneckDfCa,BottleneckDfCa,BottleneckDfCa,BottleneckDf,BottleneckDf]
            model.resnet_channel_num=[32,64,128,128,256] 
            model.resnet_layer_num=[3,4,10,13,3]
            +model.resnet_manual_stride=[1,2,2,1,2]"
    elif [ $model == 'resnetdfca152' ]; then
        config_model="model=resnet_circle $config_feat $config_circle
            model.resnet_blocks=[BottleneckDfCa,BottleneckDfCa,BottleneckDfCa,BottleneckDf,BottleneckDf]
            model.resnet_channel_num=[32,64,128,128,256] 
            model.resnet_layer_num=[3,4,20,20,3]
            +model.resnet_manual_stride=[1,2,2,1,2]"
    elif [ $model == 'ecapa2' ]; then
        config_model="model=ecapa2_circle $config_circle
            model.spec_sample_rate=8000"
    elif [ $model == 'ecapa2s1' ]; then
        config_model="model=ecapa2_circle $config_circle
            model.spec_sample_rate=8000 
            model.ecapa2_local_channel_num=[1,64,64,64,128,128]
            model.ecapa2_local_layer_num=[2,3,3,3,4]"
    elif [ $model == 'ecapa2s2' ]; then
        config_model="model=ecapa2_circle $config_circle
            model.spec_sample_rate=8000 
            model.spec_n_fft=254 model.ecapa2_feature_dim=128
            model.ecapa2_local_channel_num=[1,64,64,64,128,128]
            model.ecapa2_local_layer_num=[2,3,3,3,4]"
    elif [ $model == 'resnet34' ]; then
        config_model="model=resnet_circle $config_feat $config_circle
            model.resnet_channel_num=[32,64,128,256]"
    else
        echo invalid model: $model
        exit 1
    fi

    if [ $lrconfig == 'cycv1' ]; then
        half_cycle=$((one_epoch*4))
        cycle_num=3
    elif [ $lrconfig == 'cycv2' ]; then
        half_cycle=$((one_epoch*5))
        cycle_num=5
    fi
    one_cycle=$((half_cycle*2))

    config_optim1="optim/algo=adamw optim.algo.weight_decay=1e-4 optim/schedule=cyclic
        optim.schedule.scheduler.step_size_up=$half_cycle
        optim.schedule.scheduler.step_size_down=$half_cycle"
    config_optim2="optim/algo=adamw optim.algo.lr=1e-4 optim.algo.weight_decay=1e-4 
        optim/schedule=constant model.circle_intertop_k=1"
    config_optim3="optim/algo=adamw optim.algo.weight_decay=1e-4 
        optim/schedule=cyclic optim.schedule.scheduler.max_lr=1e-4
        optim.schedule.scheduler.step_size_up=$((one_epoch/2/3))
        optim.schedule.scheduler.step_size_down=$((one_epoch/2/3))
        model.circle_intertop_k=1"
    mod=${data}_${lrconfig}
    config_train="trainer.max_steps=$((one_cycle*cycle_num))
        callback.checkpoint.every_n_train_steps=$((one_cycle))
        trainer.val_check_interval=1.0 trainer.limit_val_batches=1.0
        trainer.detect_anomaly=false trainer.sync_batchnorm=false
        mod=$mod gpus=1 trainer.precision=16 git_commit=$commit" 
    work_dir=$PWD/log/$pro/$exp/$mod
    path=$work_dir/train/lightning_logs
    config_stage1="$config_base $config_data $config_model $config_optim1 $config_train"
    config_stage2="$config_base $config_data_ft $config_model $config_optim2 $config_train
        trainer.max_epochs=1 spk_offset=0 callback.checkpoint.every_n_train_steps=1000
        trainer.val_check_interval=1000 trainer.precision=32 
        trainer.accumulate_grad_batches=$ga_ft
        checkpoint=$path/version_0/checkpoints/last.ckpt"
    config_stage3="$config_base $config_data_ft $config_model $config_optim3 $config_train
        trainer.max_steps=$((one_epoch/3)) spk_offset=0 callback.checkpoint.every_n_train_steps=1000
        trainer.val_check_interval=1000 trainer.precision=32 
        trainer.accumulate_grad_batches=$ga_ft
        checkpoint=$path/version_0/checkpoints/last.ckpt"
    
    export CUDA_VISIBLE_DEVICES=0,1,2,3
    if [ $option == 'train' -o $option == 'debug' ]; then
        python train.py $config_stage1 $config_debug
        # python train.py $config_stage2 $config_debug
        # python train.py $config_stage3 $config_debug
    elif [[ $option =~ 'eval' ]]; then
        for eval_set in ${eval_sets[*]}; do
            echo $eval_set
            get_sr_dataset $eval_set
            config_eval_enroll="project_name=$pro experiment_name=$exp mod=$mod 
                stage=eval sample_rate=8000 data_folder=$data_folder wavlist=$enroll_list 
                keepdims=False $config_model"
            config_eval_test="project_name=$pro experiment_name=$exp mod=$mod 
                stage=eval sample_rate=8000 data_folder=$data_folder wavlist=$test_list 
                keepdims=False $config_model"
            if [[ $option =~ 'last' ]]; then
                eva_last 3
            elif [[ $option =~ 'mid' ]]; then
                eva_mid 0 0 1 2
                eva_mid 1 3 1 5
            else
                echo invalid evaluation option: $option
                exit 0
            fi
        done
    elif [ $option == 'extract' ]; then
        get_train_dataset $data
        config_ext_train="project_name=$pro experiment_name=$exp mod=$mod stage=eval sample_rate=8000
            data_folder=$data_folder wavlist=$wavlist keepdims=False $config_model"
        # extract_train_embedding 5
        extract_train_embedding_aug 5
    elif [ $option == 'plda' ]; then
        source scripts/ga_wuxi/func_plda.sh
        get_train_dataset $data
        for eval_set in ${eval_sets[*]}; do
            echo $eval_set
            get_sr_dataset $eval_set
            plda_backend 5
        done
    fi
}

# extract_train_embedding()

run $option $gpu_num $data $model $lrconfig
