#!/usr/bin/env bash
set -euo pipefail
# set -euxo pipefail
# set +x

# source scripts/path_data.sh
# source scripts/ga24/func_base.sh

option=${1:?missing option}
gpu_num=${2:?missing gpu_num}
data=${3:?missing data}
model=${4:?missing model}
lrconfig=${5:?missing lrconfig}
cuda_idx=${6:?missing cuda_idx}
frame_num=${7:-256}
train_type=${8:-}
augment=${9:-True}
project_name_override=${10:-}
best_manifest_path=${11:-}
pseudo=${PSEUDO:-False}
commit=${GIT_COMMIT:-}
if [ -z "$commit" ]; then
    commit=$(git rev-parse HEAD 2>/dev/null || true)
fi
commit=${commit:-unknown}
python_bin=${PYTHON_BIN:-python}
if ! command -v "$python_bin" >/dev/null 2>&1; then
    if [ -x /workplace/conda/bin/python ]; then
        python_bin=/workplace/conda/bin/python
    elif command -v python3 >/dev/null 2>&1; then
        python_bin=python3
    else
        echo "Python interpreter not found; set PYTHON_BIN" >&2
        exit 1
    fi
fi

function run() {
    option=$1
    gpu_num=$2
    data=$3
    model=$4
    lrconfig=$5
    cuda_idx=$6
    frame_num=$7
    train_type=$8
    augment=$9
    project_name_override=${10}
    best_manifest_path=${11}
    use_pair_consistency=False
    if [ -z "$train_type" ]; then
        if [ $data == 'line_dataset_consistency' ]; then
            train_type='consistency_ger'
            use_pair_consistency=True
        else
            train_type='online_ger'
            use_pair_consistency=False
        fi
    fi
    # online_ger online offline mix jtc_fine_tune online_mixnoise consistency_ger
    local_norm=False
    local_loss=True
    focal_loss=False
    mask_balanced_loss=False
    save_flag=False
    random_length=False
    dropout=0.5
    batch_size=32
    if [ "$model" == 'FreqLineNetV3' ]; then
        # The temporal global stream is substantially heavier than legacy models.
        batch_size=4
    fi
    consistency_a=0.2
    echo $option
    if [ $option == 'debug' ]; then
        debug_max_epochs=${FREQ_LINE_DEBUG_MAX_EPOCHS:-2}
        debug_train_batches=${FREQ_LINE_DEBUG_TRAIN_BATCHES:-2}
        pro=debug
        config_debug="gpus=1 trainer.max_epochs=$debug_max_epochs
            trainer.limit_train_batches=$debug_train_batches
            trainer.val_check_interval=1.0 
            trainer.limit_val_batches=1
            +freq_line_v3_max_epochs=$debug_max_epochs"
    else
        time_tag=$(date +%F)
        pro="${time_tag}-${model}-lr4e-framelength${frame_num}-${train_type}-localloss${local_loss}-augment${augment}"
        config_debug=""
    fi
    if [ -n "$project_name_override" ]; then
        pro=$project_name_override
    fi
    exp=$model
    config_base="project_name=$pro experiment_name=$exp task=LineSpecDetec"
    config_data_common="data.dataloader.num_workers=40
                        data/pipeline=default_serial_spec
                        "
    # 指定数据位置的配置文件
    if [ $data == 'line_dataset' ]; then
        config_data_common="$config_data_common"

        config_data_tmp="data/dataset=line_dataset
                     $config_data_common
                     data.dataset.sample_rate=2000
                     data.dataset.has_valid=True
                     data.dataset.n_frames=300
                     data.dataset.frame_num=$frame_num
                     data.dataset.RandomLenth=$random_length
                     sample_rate=2000
                     data.dataset.noise_type=white
                     data.dataloader.batch_size=$batch_size
                     "

        if [ $augment == 'False' ]; then
            config_data1="$config_data_tmp data.dataset.intermittency=False 
                          data.dataset.freq_shift=False data.dataset.time_masking=False"
        else
            config_data1="$config_data_tmp"
        fi

    elif [ $data == 'line_dataset_consistency' ]; then
        config_data_common="$config_data_common"

        config_data1="data/dataset=line_dataset_consistency
                     $config_data_common
                     data.dataset.sample_rate=2000
                     data.dataset.has_valid=True
                     data.dataset.n_frames=300
                     data.dataset.frame_num=$frame_num
                     data.dataset.RandomLenth=$random_length
                     sample_rate=2000
                     data.dataset.noise_type=white
                     data.dataloader.batch_size=$batch_size"

    elif [ $data == 'jtc_line_dataset' ]; then

        config_data_common="$config_data_common"
        config_data1="data/dataset=jtc_line_dataset
                      data/pipeline=default_serial_spec
                      data.dataset.has_valid=True
                      data.dataloader.batch_size=$batch_size"
                      
    elif [ $data == 'mix_line_dataset' ]; then

        config_data_common="$config_data_common"
        config_data1="data/dataset=mix_line_dataset
                      data/pipeline=default_serial_spec
                      data.dataset.has_valid=True
                      data.dataloader.batch_size=$batch_size"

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
                      model.frame_num=$frame_num model.freq_num=256
                      model.batch_size=$batch_size model.use_ConsistencyLoss=False
                      model.use_local_loss=$local_loss model.local_loss_weight=0.3 model.local_norm=$local_norm
                      model.Transformer_hidden_dim=512 model.Transformer_input_dim=512 model.use_random_length=$random_length
                      model.Transformer_dropout=$dropout"

    elif [ $model == 'FLDNet' ]; then
        config_model="model=FLDNet model.model_type=FLDNet
                      model.use_ls_loss=$local_loss model.ls_loss_weight=0.1
                      model.use_pair_consistency=$use_pair_consistency model.pair_consistency_weight=$consistency_a
                      model.frame_num_max=$frame_num model.freq_num=256 model.is_random_length_train=$random_length
                      model.is_add_vit=False"

    elif [ $model == 'FLDNet_meant' ]; then
        config_model="model=FLDNet_meant model.model_type=DualBranchFLDNet
                      model.use_ls_loss=$local_loss model.ls_loss_weight=0.1
                      model.use_pair_consistency=$use_pair_consistency model.pair_consistency_weight=$consistency_a
                      model.frame_num_max=$frame_num model.freq_num=256 model.is_random_length_train=$random_length
                      model.is_add_vit=False"

    elif [ $model == 'DualFLDNet' ]; then
        config_model="model=FLDNet model.model_type=DualBranchFLDNet model.upsampletype=carafe model.swin_img_size=[$frame_num,256]
                      model.use_ls_loss=$local_loss model.ls_loss_weight=0.1
                      model.use_pair_consistency=$use_pair_consistency model.pair_consistency_weight=$consistency_a
                      model.frame_num_max=$frame_num model.freq_num=256 model.is_random_length_train=$random_length
                      model.is_add_vit=False"

    elif [ $model == 'DualFLDNet_v2' ]; then
        config_model="model=FLDNet model.model_type=DualBranchFLDNet_v2 model.upsampletype=carafe model.swin_img_size=[$frame_num,256]
                      model.use_ls_loss=$local_loss model.ls_loss_weight=0.1
                      model.use_pair_consistency=$use_pair_consistency model.pair_consistency_weight=$consistency_a
                      model.frame_num_max=$frame_num model.freq_num=256 model.is_random_length_train=$random_length
                      model.is_add_vit=False"

    elif [ $model == 'PGLGNet' ]; then
        config_model="model=PGLGNet
                      model.input_size=[$frame_num,256]
                      model.frame_num_max=$frame_num model.freq_num=256 model.is_random_length_train=$random_length
                      model.use_pair_consistency=$use_pair_consistency model.pair_consistency_weight=$consistency_a
                      model.loss.centerline.enable=$local_loss
                      model.loss.distance.enable=$local_loss
                      model.loss.ridge_aux.enable=$local_loss"

    elif [ $model == 'FreqLineNetV3' ]; then
        config_model="model=FreqLineNetV3
                      model.input_size=[$frame_num,256]
                      model.frame_num_max=$frame_num model.freq_num=256 model.is_random_length_train=$random_length
                      model.use_ls_loss=$local_loss model.ls_loss_weight=0.1
                      model.use_pair_consistency=$use_pair_consistency model.pair_consistency_weight=$consistency_a
                      model.target_threshold=0.2
                      data.dataset.robust_validation=True data.dataset.robust_val_samples=600
                      data.dataset.robust_time_masking=False
                      data.dataset.robust_intermittency=True data.dataset.robust_freq_shift=True
                      data.dataset.allow_noise_only=True data.dataset.h0_ratio=0.10
                      data.dataloader.val_batch_size=$batch_size
                      callback.checkpoint.monitor=val_line_f1 callback.checkpoint.mode=max
                      callback.checkpoint.filename='{epoch:03d}-{step}-{val_line_f1:.4f}-{val_LLA:.4f}'"

    elif [ $model == 'BiSeNetV2' ]; then
        config_model="model=FLDNet model.model_type=BiSeNetV2
                      model.use_ls_loss=$local_loss model.ls_loss_weight=0.1
                      model.use_pair_consistency=$use_pair_consistency model.pair_consistency_weight=$consistency_a
                      model.frame_num_max=$frame_num model.freq_num=256 model.is_random_length_train=$random_length
                      model.is_add_vit=False"

    elif [ $model == 'TransFuse' ]; then
        config_model="model=FLDNet model.model_type=TransFuse
                      model.use_ls_loss=$local_loss model.ls_loss_weight=0.1
                      model.use_pair_consistency=$use_pair_consistency model.pair_consistency_weight=$consistency_a
                      model.frame_num_max=$frame_num model.freq_num=256 model.is_random_length_train=$random_length
                      model.is_add_vit=False"

    elif [ $model == 'SwinUNet' ]; then
        config_model="model=FLDNet model.model_type=SwinUNet model.swin_unet_img_size=[$frame_num,256]
                      model.use_ls_loss=$local_loss model.ls_loss_weight=0.1
                      model.use_pair_consistency=$use_pair_consistency model.pair_consistency_weight=$consistency_a
                      model.frame_num_max=$frame_num model.freq_num=256 model.is_random_length_train=$random_length
                      model.is_add_vit=False"

    elif [ $model == 'DeepLofar' ]; then
        if [ $train_type == 'consistency_ger' ]; then
            echo "DeepLofar does not support consistency_ger because it requires H0/H1 batches."
            exit 1
        fi
        config_model="model=DeepLofar
                      model.backbone=alexnet model.in_channels=1 model.num_classes=1
                      model.frame_num_max=$frame_num model.freq_num=256 model.is_random_length_train=$random_length
                      model.use_ls_loss=True model.ls_loss_weight=0.1
                      model.saliency_mode=bp model.dropout=$dropout
                      data.dataset.allow_noise_only=False data.dataset.h0_ratio=0.0
                      data.dataset.n_frames=$frame_num
                      callback.checkpoint.monitor=val_LLA
                      callback.checkpoint.mode=max
                      callback.checkpoint.filename='{global_step}-{tra_loss:.3f}-{val_LLA:.3f}'"

    elif [ $model == 'FLDNet_transformer' ]; then
        config_model="model=FLDNet_transformer
                      model.frame_num_max=$frame_num model.freq_num=256
                      model.use_ls_loss=$local_loss model.ls_loss_weight=0.4
                      model.Transformer_hidden_dim=256
                      model.Transformer_dropout=$dropout"   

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

    one_epoch=85
    if [ "$model" == 'FreqLineNetV3' ]; then
        effective_batch=$((batch_size * gpu_num))
        one_epoch=$(((5400 + effective_batch - 1) / effective_batch))
    fi
    if [ $lrconfig == 'cycv1' ]; then
        echo "WARNING: legacy CyclicLR baseline enabled; mixed_lr will not override scheduler under legacy mode."
        half_cycle=$((one_epoch))
        cycle_num=25
        config_optim1="optim/algo=adamw optim.algo.weight_decay=1e-4 optim/schedule=cyclic
            optim.schedule.scheduler.step_size_up=$half_cycle
            optim.schedule.scheduler.step_size_down=$half_cycle
            optim.schedule.scheduler.max_lr=1e-4 optim.schedule.scheduler.base_lr=1e-6"
        one_cycle=$((half_cycle*2))

    elif [ $lrconfig == 'constant' ]; then
        constant_lr=${FREQ_LINE_BASE_LR:-3e-5}
        config_optim1="optim/algo=adamw optim.algo.weight_decay=1e-4 optim.algo.lr=$constant_lr
                       optim/schedule=constant"
        one_cycle=$one_epoch
    
    elif [ $lrconfig == 'warmup' ]; then # TODO
        config_optim1="optim/algo=adam optim.algo.weight_decay=1e-4 optim.algo.lr=1e-3
                       optim/schedule=constant "
        one_cycle=$one_epoch
    else
        echo invalid lrconfig: $lrconfig
        exit 1
    fi
    if [ "$lrconfig" == 'constant' ]; then
        echo "FreqLine LR policy: scheduler=constant fixed_stage_lr=${FREQ_LINE_BASE_LR:-3e-5} mixed_stage_lr=${FREQ_LINE_MIXED_LR:-1e-5} mixed_lr_mode=${FREQ_LINE_MIXED_LR_MODE:-override}"
    elif [ "$lrconfig" == 'cycv1' ]; then
        echo "FreqLine LR policy: scheduler=cyclic fixed_stage_lr=base=1e-6,max=1e-4 mixed_stage_lr=${FREQ_LINE_MIXED_LR:-1e-5} mixed_lr_mode=${FREQ_LINE_MIXED_LR_MODE:-legacy}"
    fi

    mod=${data}_${lrconfig}
    config_train_common="
        callback.checkpoint.every_n_train_steps=$((one_cycle))
        callback.checkpoint.save_top_k=3
        trainer.detect_anomaly=false trainer.sync_batchnorm=false
        mod=$mod gpus=$gpu_num trainer.precision=16 git_commit=$commit"
    if [ -n "$best_manifest_path" ]; then
        config_train_common="$config_train_common
            +save_best_manifest=True +best_manifest_path='$best_manifest_path'"
    fi
    work_dir=$PWD/log/$pro/$exp/$mod
    path=$work_dir/train/lightning_logs
    
    # trainer.max_steps=$((one_cycle*cycle_num))
    curriculum_overrides=""
    mixed_lr_mode=${FREQ_LINE_MIXED_LR_MODE:-}
    if [ -z "$mixed_lr_mode" ]; then
        if [ "$lrconfig" == 'cycv1' ]; then
            mixed_lr_mode=legacy
        else
            mixed_lr_mode=override
        fi
    fi
    resume_flag=False
    if [ -n "${FREQ_LINE_CURRICULUM_STATE_PATH:-}" ]; then
        curriculum_overrides="$curriculum_overrides curriculum_state_path='${FREQ_LINE_CURRICULUM_STATE_PATH}'"
    fi
    if [ -n "${FREQ_LINE_RESUME_CHECKPOINT:-}" ]; then
        resume_flag=True
        curriculum_overrides="$curriculum_overrides resume_checkpoint='${FREQ_LINE_RESUME_CHECKPOINT}' checkpoint='${FREQ_LINE_RESUME_CHECKPOINT}'"
    fi
    if [ -n "${FREQ_LINE_START_GLOBAL_EPOCH:-}" ]; then
        curriculum_overrides="$curriculum_overrides curriculum.start_global_epoch=${FREQ_LINE_START_GLOBAL_EPOCH}"
    fi
    if [ -n "${FREQ_LINE_SNRS:-}" ]; then
        curriculum_overrides="$curriculum_overrides curriculum.snrs=[${FREQ_LINE_SNRS}]"
    fi
    if [ -n "${FREQ_LINE_EPOCHS_PER_SNR:-}" ]; then
        curriculum_overrides="$curriculum_overrides curriculum.epochs_per_snr=${FREQ_LINE_EPOCHS_PER_SNR}"
    fi
    if [ -n "${FREQ_LINE_MIXED_EPOCHS:-}" ]; then
        curriculum_overrides="$curriculum_overrides curriculum.mixed_epochs=${FREQ_LINE_MIXED_EPOCHS}"
    fi
    if [ -n "${FREQ_LINE_MIXED_LR:-}" ]; then
        curriculum_overrides="$curriculum_overrides curriculum.mixed_lr=${FREQ_LINE_MIXED_LR}"
    fi
    curriculum_overrides="$curriculum_overrides curriculum.mixed_lr_mode=${mixed_lr_mode}"
    if [ -n "${FREQ_LINE_MAX_EPOCHS:-}" ]; then
        curriculum_overrides="$curriculum_overrides +freq_line_v3_max_epochs=${FREQ_LINE_MAX_EPOCHS}"
    fi
    config_stage1="$config_base $config_data1 $config_model $config_optim1 $config_train_common $curriculum_overrides
                    mix_train=False
                    pseudo=$pseudo
                    trainer.limit_val_batches=1.0
                    trainer.check_val_every_n_epoch=1
                    resume=$resume_flag
                    callback.checkpoint.every_n_train_steps=$one_epoch
                    callback.checkpoint.save_last=True
                    label_exist=True
                    save_flag=$save_flag
                    train_type=$train_type" # simulate

    if [ "$model" == 'FreqLineNetV3' ]; then
        # Save after validation so best_model_path and val_LLA refer to the same epoch.
        config_stage1="$config_stage1
            callback.checkpoint.every_n_train_steps=null
            callback.checkpoint.every_n_epochs=1"
    fi

    if [ $train_type == 'jtc_fine_tune' ]; then
        config_stage1="$config_stage1 resume=True checkpoint=/workplace/exp_lite/output_0802/model/0915_FLDNet/last.ckpt"
    fi                

    export CUDA_VISIBLE_DEVICES=$cuda_idx
    if [ $option == 'train' -o $option == 'debug' ]; then
        "$python_bin" train.py $config_stage1 $config_debug
        # python train.py $config_stage2 $config_debug
    fi
}
# bash ./scripts/run_line_spec.sh train 1 line_dataset Conv1DEncoderDecoder cycv1 1
# bash ./scripts/run_line_spec_v2.sh train 1 line_dataset LineSpecDetec cycv1 1
# bash ./scripts/run_line_spec_v2.sh train 1 line_dataset FLDNet_transformer cycv1 5
# bash ./scripts/run_line_spec_v2.sh debug 1 line_dataset FLDNet cycv1 0
# bash ./scripts/run_line_spec_v2.sh train 1 line_dataset FLDNet cycv1 0
# bash ./scripts/run_line_spec_v2.sh train 2 line_dataset DualFLDNet cycv1 0
# bash scripts/run_line_spec_v2.sh train 1 line_dataset SwinUNet cycv1 0 256
# bash ./scripts/run_line_spec_v2.sh train 1 line_dataset DeepLofar cycv1 0 256 online_ger
# bash scripts/run_line_spec_v2.sh train 1 line_dataset_consistency DualFLDNet cycv1 0 256 consistency_ger
# bash scripts/run_line_spec_v2.sh train 1 line_dataset PGLGNet cycv1 0 256 online_ger
# bash scripts/run_line_spec_v2.sh train 1 mix_line_dataset PGLGNet cycv1 0 256 online_ger
run "$option" "$gpu_num" "$data" "$model" "$lrconfig" "$cuda_idx" "$frame_num" "$train_type" "$augment" "$project_name_override" "$best_manifest_path"
