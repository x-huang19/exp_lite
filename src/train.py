from omegaconf import DictConfig
from pytorch_lightning.loggers import TensorBoardLogger
from src.build import build_pipeline, build_task, build_dataset, build_trainer, build_model
from pytorch_lightning import seed_everything
from torch.utils.data import DataLoader
from src.utils import print
from omegaconf import OmegaConf
import os
import random
import torch
from pathlib import Path
import json
from src.pipeline.hard_sample_controller import PhysicsHardSampleController


def _is_freq_line_v3(cfg: DictConfig) -> bool:
    model_cfg = cfg.get("model", {})
    return str(model_cfg.get("model_name", "")) == "FreqLineNetV3"


def _uses_new_bi_eg_curriculum(cfg: DictConfig) -> bool:
    model_cfg = cfg.get("model", {})
    model_target = str(model_cfg.get("_target_", ""))
    # Both BiEG families share the one-fit continuous curriculum so rungs of
    # the structure-validation program train under an identical Trainer
    # lifecycle, dataset pipeline, and validation population. The legacy
    # per-SNR loop below rebuilds the Trainer per stage and overrides
    # max_epochs itself, which breaks controlled comparisons.
    return (
        any(name in model_target for name in ("BiEGTrajLGNet", "BiEGPGLGNetLite", "CAUNet"))
        and bool(cfg.get("new_data_root", ""))
    )


def _set_fixed_freq_validation(cfg: DictConfig, val_dataset_dir: str, snr_range):
    """Keep one comparable validation population across curriculum stages."""
    cfg.data.dataset.name_val = [f"snr_-{snr}_val" for snr in snr_range]
    cfg.data.dataset.ground_truths_val = [
        os.path.join(val_dataset_dir, f"snr_-{snr}_val.txt")
        for snr in snr_range
    ]

def OTA_smooth(p: torch.Tensor):
    # 对数据进行OTA平滑
    """
    频谱平滑算法，用于水下被动声纳信号处理中去除连续谱的干扰
    
    参数:
        p: 输入频谱矩阵 (torch.Tensor)，形状为 [B, nf, nt]
           其中 B 为批次大小 nf 为频率点数 nt 为时间点数
        
    返回:
        out: 平滑后的频谱矩阵 (torch.Tensor)，与输入 p 形状相同 [B, nf, nt]
    """
    # p 的原始形状是 [B, nf, nt]
    # 将 nf 和 nt 维度交换，得到 [B, nt, nf] 以便按列（原始频率）处理
    p_t = p.permute(0, 2, 1)
    B, nt, nf = p_t.shape

    M = 1  # 窗口大小
    alpha = 1.2  # 阈值系数

    # 边缘填充
    # p_t[:, :, 0:1] 形状为 [B, nt, 1]。将其扩展为 [B, nt, M]
    pad_val_start = p_t[:, :, 0:1].expand(-1, -1, M)
    # p_t[:, :, -1:] 形状为 [B, nt, 1]。将其扩展为 [B, nt, M]
    pad_val_end = p_t[:, :, -1:].expand(-1, -1, M)
    
    # 沿维度2（nf 维度）拼接
    padded_p = torch.cat((pad_val_start, p_t, pad_val_end), dim=2)  # 形状为 [B, nt, M + nf + M]

    out = torch.zeros_like(p_t, device=p.device, dtype=p.dtype) # 形状为 [B, nt, nf]

    for k_col_padded in range(M, M + nf):  # k_col_padded 遍历 padded_p 中的中心列的原始索引范围 (对应 nf 维度)
        
        window = padded_p[:, :, k_col_padded - M : k_col_padded + M + 1]  # 获取窗口数据; 形状 [B, nt, 2*M+1]
        tmp_sorted, _ = torch.sort(window, dim=2)  # 对窗口内的值进行排序 (沿维度2, 即窗口维度)
        
        # 确保 tmp_sorted 是浮点型以便计算均值
        tmp_mean = torch.mean(tmp_sorted.float(), dim=2, keepdim=True)  # 计算窗口内的平均值; 形状 [B, nt, 1]
        tmp_flag = tmp_sorted < (alpha * tmp_mean)  # 标记小于阈值(alpha*平均值)的点; BoolTensor, 形状 [B, nt, 2*M+1]
        
        # 只对标记点进行加权平均
        denominator = torch.sum(tmp_flag, dim=2, dtype=p.dtype) # 分母; 形状 [B, nt]
        numerator = torch.sum(tmp_sorted * tmp_flag, dim=2)  # 分子; 形状 [B, nt]
        
        # 处理可能的除零情况
        final_mean = torch.zeros(B, nt, device=p.device, dtype=p.dtype) # 形状 [B, nt]
        
        nonzero_idx = torch.abs(denominator) > 1e-9 # 选择分母不为零的索引, 形状 [B, nt]
        
        final_mean[nonzero_idx] = numerator[nonzero_idx] / denominator[nonzero_idx]
        
        # out 的列索引对应于 p_t 的列索引
        out[:, :, k_col_padded - M] = final_mean

    return out.permute(0, 2, 1) # 转置回原始形状 [B, nf, nt]

def extract_compensated_spectrum(P: torch.Tensor, eps=1e-9):
    """
    提取补偿后的频谱图，包含连续谱估计、减去连续谱并进行补偿和归一化
    
    参数:
        P: 输入频谱矩阵 (torch.Tensor)，形状为 [B, nf, nt]，
           其中 B 为批次大小，nf 为频率点数，nt 为时间点数
        
    返回:
        compensated_spectrum: 补偿后的频谱矩阵 (torch.Tensor)，形状为 [B, nf, nt]
    """ 
    # P 的形状为 [B, nf, nt]
    
    continuous_spectrum = OTA_smooth(P)  # P 是张量, 返回张量, 形状 [B, nf, nt]
    sf = P
    sf_smooth = continuous_spectrum  # 形状 [B, nf, nt]
    
    # 频谱补偿
    y_before_compensate = sf - sf_smooth  # 形状 [B, nf, nt]
    
    # 计算 sf_smooth 每列的最小值和最大值 (沿维度1，即频率轴 nf)
    # .values 用于获取值张量，丢弃索引张量
    sf_smooth_min_vals = torch.min(sf_smooth, dim=1, keepdim=True).values  # 形状 [B, 1, nt]
    sf_smooth_max_vals = torch.max(sf_smooth, dim=1, keepdim=True).values  # 形状 [B, 1, nt]

    sf_smooth_range = sf_smooth_max_vals - sf_smooth_min_vals  # 形状 [B, 1, nt]
    
    # 归一化 sf_smooth 用于计算补偿因子
    # (sf_smooth - 其对应频率轴的最小值) / (其对应频率轴的范围 + eps)
    # PyTorch 会自动进行广播
    sf_compensate = (sf_smooth - sf_smooth_min_vals) / (sf_smooth_range + eps)  # 形状 [B, nf, nt]
    
    y = y_before_compensate / (1 + sf_compensate + eps)  # 形状 [B, nf, nt], 为分母也添加eps
    
    # 归一化 y
    # 计算 y 每列的最小值和最大值 (沿维度1，即频率轴 nf)
    y_min_vals = torch.min(y, dim=1, keepdim=True).values  # 形状 [B, 1, nt]
    y_max_vals = torch.max(y, dim=1, keepdim=True).values  # 形状 [B, 1, nt]

    y_range = y_max_vals - y_min_vals  # 形状 [B, 1, nt]
    
    # (y - 其对应频率轴的最小值) / (其对应频率轴的范围 + eps)
    y_normalized = (y - y_min_vals) / (y_range + eps)  # 形状 [B, nf, nt]
    
    # 存储结果
    compensated_spectrum = y_normalized
    
    return y, compensated_spectrum

def preprocess_spec_train(x, label):
    """
    x: B F T
    add OTA filter
    add data augmetation
    只对x进行拆分 之后解码器进行还原
    """
    x, _ = extract_compensated_spectrum(x.transpose(1, 2)) # 背景均衡
    x = x.transpose(1, 2) # B T F
    x_feat = x.clone()

    return x_feat, label

def _is_main_process() -> bool:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True

def save_best_checkpoint_manifest(trainer, cfg: DictConfig, run_dir=None):
    """Persist Lightning's selected best checkpoint without guessing by filename."""
    if not bool(cfg.get("save_best_manifest", False)):
        return None
    if not _is_main_process():
        return None
    checkpoint_callback = getattr(trainer, "checkpoint_callback", None)
    if checkpoint_callback is None:
        raise RuntimeError("save_best_manifest=true but the trainer has no checkpoint callback")
    best_model_path = getattr(checkpoint_callback, "best_model_path", "")
    if not best_model_path:
        monitor = getattr(checkpoint_callback, "monitor", None)
        available = sorted(str(key) for key in getattr(trainer, "callback_metrics", {}).keys())
        raise RuntimeError(
            f"Lightning did not report a best_model_path for monitor {monitor!r}; "
            f"available metrics: {available}"
        )
    monitor = getattr(checkpoint_callback, "monitor", None)
    best_model_path = str(Path(best_model_path).expanduser().resolve())
    if not Path(best_model_path).is_file():
        raise FileNotFoundError(f"Best checkpoint does not exist: {best_model_path}")
    last_model_path = getattr(checkpoint_callback, "last_model_path", "")
    last_model_path = str(Path(last_model_path).expanduser().resolve()) if last_model_path else ""
    log_dir = Path(trainer.logger.log_dir).resolve()
    config_path = log_dir / "config_final.yaml"
    manifest_path_cfg = cfg.get("best_manifest_path", None)
    if manifest_path_cfg:
        manifest_path = Path(str(manifest_path_cfg)).expanduser().resolve()
    else:
        manifest_path = log_dir / "best_checkpoint.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    score = getattr(checkpoint_callback, "best_model_score", None)
    if hasattr(score, "detach"):
        score = float(score.detach().cpu())
    elif score is not None:
        score = float(score)
    payload = {
        "best_model_path": best_model_path,
        "best_model_score": score,
        "monitor": monitor,
        "mode": checkpoint_callback.mode,
        "last_model_path": last_model_path,
        "config_path": str(config_path),
        "run_dir": str(Path(run_dir).resolve() if run_dir else manifest_path.parent),
    }
    for callback in getattr(trainer, "checkpoint_callbacks", []) or []:
        role = getattr(callback, "freq_line_role", None)
        if role:
            role_path = getattr(callback, "best_model_path", "")
            if role_path:
                payload[f"best_{role}_path"] = str(Path(role_path).expanduser().resolve())
                score_value = getattr(callback, "best_model_score", None)
                if hasattr(score_value, "detach"):
                    score_value = float(score_value.detach().cpu())
                elif score_value is not None:
                    score_value = float(score_value)
                payload[f"best_{role}_score"] = score_value
    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(f"Saved best checkpoint manifest: {manifest_path}")
    return manifest_path


def fit_and_save(trainer, task, dataset, cfg: DictConfig, ckpt_path: str = None) -> None:
    if ckpt_path is None:
        ckpt_path = cfg.get("resume_checkpoint", None)
        if ckpt_path is None and bool(cfg.get("resume", False)):
            ckpt_path = cfg.get("checkpoint", None)
        if ckpt_path is None:
            ckpt_path = cfg.get("ckpt_path", None)
    trainer.fit(task, datamodule=dataset, ckpt_path=ckpt_path)
    if bool(getattr(trainer, "is_global_zero", _is_main_process())):
        log_dir = Path(trainer.logger.log_dir)
        # TensorBoardLogger creates version directories lazily.  Materialize the
        # global-zero directory before persisting stage metadata.
        log_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(
            cfg,
            log_dir / "config_final.yaml"
        )
    save_best_checkpoint_manifest(trainer, cfg)
    return trainer


def _freq_line_v3_curriculum(cfg: DictConfig, task, dataset, trainer):
    """Fit one continuous trainer over the configured six-stage curriculum."""
    from src.callbacks.freq_line_curriculum import FreqLineCurriculumCallback

    total_epochs = FreqLineCurriculumCallback.total_epochs(cfg)
    start_epoch = int(cfg.get("curriculum", {}).get("start_global_epoch", 0))
    requested_epochs = int(cfg.get("freq_line_v3_max_epochs", total_epochs))
    # start_global_epoch is a schedule offset for partial/debug runs; a normal
    # run remains exactly 60 epochs.
    cfg.trainer.max_epochs = requested_epochs
    resume_checkpoint = cfg.get("resume_checkpoint", None)
    if resume_checkpoint is None and bool(cfg.get("resume", False)):
        resume_checkpoint = cfg.get("checkpoint", None)
    if resume_checkpoint:
        print(
            "FreqLine resume: "
            f"checkpoint={resume_checkpoint} restored_model_state=True "
            "restored_optimizer_state=True restored_scheduler_state=True "
            "restored_global_step=True restored_global_epoch=True"
        )
    fit_and_save(trainer, task, dataset, cfg, ckpt_path=resume_checkpoint)

def _get_hard_generation_cfg(cfg: DictConfig):
    if "train" in cfg and cfg.train is not None and "hard_generation" in cfg.train:
        return cfg.train.hard_generation
    if "hard_generation" in cfg:
        return cfg.hard_generation
    return {"enable": False}

def _metrics_from_trainer(trainer):
    metrics = {}
    for key, value in getattr(trainer, "callback_metrics", {}).items():
        try:
            metrics[key] = float(value.detach().cpu())
        except Exception:
            try:
                metrics[key] = float(value)
            except Exception:
                pass
    return metrics

def _fit_stage_with_hard_controller(trainer, task, dataset, cfg: DictConfig, controller: PhysicsHardSampleController):
    trainer = fit_and_save(trainer, task, dataset, cfg)
    controller.update(_metrics_from_trainer(trainer))
    controller.apply_to_cfg(cfg)
    return trainer

def train(cfg: DictConfig):

    seed_everything(cfg.seed, workers=True) # workers 保证不同work进程之间的seed也不一样

    # cfg.data.dataset.Online = True
    # cfg.data.dataset.Generate = True
    # cfg.data.dataset.has_valid = False
    # cfg.data.dataset.time_masking = True
    # cfg.data.dataset.num_lines_type = 'L'
    # for snr in [10, 20, 28]:

    #     cfg.data.dataset.snr = snr * -1
    #     dataset = build_dataset(cfg)
    #     dataloader = dataset.train_dataloader()
    #     m = 0
    #     for batch in dataloader:
    #         spec = batch.network_input.squeeze_(1)
    #         label = batch.ground_truth.squeeze_(1)
    #         x_feat, label = preprocess_spec_train(spec, label)
    #         visualize_spec_and_label(spec.squeeze(), label.squeeze(), pred = x_feat.squeeze(), save_path = f'/workplace/exp_lite/log/simulate_data_png_0626new_online_ger/{snr * -1}_{m}.png')
    #         m += 1
    #         if m > 10:
    #             break

    if cfg.train_type == 'freq_line_v3':

        cfg.data.dataset.Online = True
        cfg.data.dataset.Generate = True
        cfg.data.dataset.has_valid = True
        dataset = build_dataset(cfg)
        task = build_task(cfg)
        trainer = build_trainer(cfg)
        fit_and_save(trainer, task, dataset, cfg)

    elif cfg.train_type == 'mix':
        
        dateset = build_dataset(cfg)  # 构建数据集
        task = build_task(cfg)
        trainer = build_trainer(cfg)  # 构建训练器
        fit_and_save(trainer, task, dateset, cfg)

    elif cfg.train_type in ('online_ger', 'pglg_online_ger'):

        ##### online_ger training #####
        cfg.data.dataset.Online = True
        cfg.data.dataset.Generate = True
        cfg.data.dataset.has_valid = True
        if _uses_new_bi_eg_curriculum(cfg):
            # The trajectory model follows one continuous BiEG curriculum.
            # Do not enter the legacy per-SNR loop below, which rebuilds the
            # Trainer and overwrites CLI max_epochs at every stage.
            if cfg.data.dataset.get("simulation", {}).get("version") != "line_sim_v4_mainline":
                _set_fixed_freq_validation(
                    cfg,
                    "/workplace/exp_lite/data/simulate_data_test_frame256",
                    [20, 22, 24, 26, 28],
                )
            task = build_task(cfg)
            dataset = build_dataset(cfg)
            trainer = build_trainer(cfg)
            fit_and_save(trainer, task, dataset, cfg)
            return

        task = build_task(cfg)
        hard_controller = PhysicsHardSampleController(_get_hard_generation_cfg(cfg))
        hard_controller.apply_to_cfg(cfg)
        dataset_dir = '/workplace/exp_lite/data/simulate_data_v2'
        # val_dataset_dir = '/workplace/exp_lite/data/simulate_data_train_only_intermittency'
        # val_dataset_dir = '/workplace/exp_lite/data/simulate_data_add_strongweak'
        # val_dataset_dir = '/workplace/exp_lite/data/simulate_data_add_freqshift'
        val_dataset_dir = '/workplace/exp_lite/data/simulate_data_test_frame256'
        # snr_range = [18, 20, 22, 24, 26]
        # snr_range = [12, 16, 20, 24, 28]
        snr_range = [20, 22, 24, 26, 28]
        cfg.data.dataset.random_snr = False
        cfg.data.dataset.strong_weak = False

        if cfg.data.dataset.frame_num == 64:
            cfg.data.dataset.block_size = [6, 12]
            cfg.data.pipeline.augment_add_TimeMasking.masking_length = 6
        elif cfg.data.dataset.frame_num == 128:
            cfg.data.dataset.block_size = [6, 24]
            cfg.data.pipeline.augment_add_TimeMasking.masking_length = 12
        elif cfg.data.dataset.frame_num == 256:
            cfg.data.dataset.block_size = [6, 48]
            cfg.data.pipeline.augment_add_TimeMasking.masking_length = 20

        print("cfg.data.dataset.block_size: ", cfg.data.dataset.block_size)
        print("data.dataset.intermittency: ", cfg.data.dataset.intermittency)
        print("data.dataset.freq_shift: ", cfg.data.dataset.freq_shift)
        print("data.dataset.time_masking: ", cfg.data.dataset.time_masking)

        if _is_freq_line_v3(cfg):
            # V3 uses one continuous trainer.  The curriculum callback changes
            # only data/loss state at epoch boundaries; it never resets the
            # optimizer, scheduler, global epoch, or global step.
            _set_fixed_freq_validation(cfg, val_dataset_dir, snr_range)
            cfg.data.dataset.snr = -snr_range[0]
            cfg.data.dataset.random_snr = False
            cfg.data.dataset.num_lines_type = "L"
            cfg.data.dataset.intermittency_on_prob = 0.8
            cfg.data.dataset.jitter_prob = 0.1
            cfg.data.dataset.snr_range = [-28, -18]
            print(
                "FreqLine online H0: "
                f"h0_enabled={bool(cfg.data.dataset.allow_noise_only)} "
                f"h0_ratio={float(cfg.data.dataset.h0_ratio)}"
            )
            cfg.trainer.max_epochs = int(cfg.get("freq_line_v3_max_epochs", 60))
            dataset = build_dataset(cfg)
            trainer = build_trainer(cfg)
            _freq_line_v3_curriculum(cfg, task, dataset, trainer)
            return

        for snr in snr_range:
            
            cfg.data.dataset.snr = snr * -1
            cfg.data.dataset.name_val = [f"mix_val"]
            cfg.data.dataset.ground_truths_val = [os.path.join(val_dataset_dir, f"snr_-{snr}_val.txt")]
            
            # 1113 去掉该部分
            cfg.trainer.max_epochs = 5
            ### stage1 simple distubance default
            cfg.data.dataset.num_lines_type = 'S'
            cfg.data.dataset.intermittency_on_prob = 0.9
            cfg.data.dataset.jitter_prob = 0.05
            
            dataset = build_dataset(cfg)
            trainer = build_trainer(cfg)
            _fit_stage_with_hard_controller(trainer, task, dataset, cfg, hard_controller)

            ### stage2 complex distubance
            cfg.trainer.max_epochs = 35
            cfg.data.dataset.num_lines_type = 'L'
            cfg.data.dataset.intermittency_on_prob = 0.8
            cfg.data.dataset.jitter_prob = 0.1
            hard_controller.apply_to_cfg(cfg)
            dataset = build_dataset(cfg)
            trainer = build_trainer(cfg)
            _fit_stage_with_hard_controller(trainer, task, dataset, cfg, hard_controller)

        print(f"MixTraining")
        cfg.data.dataset.random_snr = True
        cfg.trainer.max_epochs = 50
        cfg.data.dataset.num_lines_type = 'L'
        cfg.data.dataset.name_val = [f"mix_val" for snr in snr_range]
        cfg.data.dataset.ground_truths_val = [os.path.join(val_dataset_dir, f"snr_-{snr}_val.txt") for snr in snr_range]
        cfg.data.dataset.intermittency_on_prob = 0.7
        cfg.data.dataset.jitter_prob = 0.2
        hard_controller.apply_to_cfg(cfg)
        dataset = build_dataset(cfg)
        trainer = build_trainer(cfg)
        _fit_stage_with_hard_controller(trainer, task, dataset, cfg, hard_controller)

    elif cfg.train_type == 'consistency_ger':

        ##### consistency_ger training #####
        cfg.data.dataset.Online = True
        cfg.data.dataset.Generate = True
        cfg.data.dataset.has_valid = True
        task = build_task(cfg)
        # keep same paths/ranges as online_ger
        val_dataset_dir = '/workplace/exp_lite/data/simulate_data_test_frame256'
        # snr_range = [20, 22, 24, 26, 28]
        snr_range = [18, 20, 22, 24, 26]
        cfg.data.dataset.random_snr = False
        cfg.data.dataset.strong_weak = False

        if cfg.data.dataset.frame_num == 64:
            cfg.data.dataset.pos_block_size = [6, 12]
            cfg.data.dataset.neg_block_size = [6, 12]
            cfg.data.pipeline.augment_add_TimeMasking.masking_length = 6
        elif cfg.data.dataset.frame_num == 128:
            cfg.data.dataset.pos_block_size = [6, 24]
            cfg.data.dataset.neg_block_size = [6, 24]
            cfg.data.pipeline.augment_add_TimeMasking.masking_length = 12
        elif cfg.data.dataset.frame_num == 256:
            cfg.data.dataset.pos_block_size = [6, 48]
            cfg.data.dataset.neg_block_size = [6, 48]
            cfg.data.pipeline.augment_add_TimeMasking.masking_length = 24

        print("cfg.data.dataset.block_size: ", cfg.data.dataset.block_size)
        print("cfg.model.swin_img_size: ", cfg.model.swin_img_size)
        print("data.dataset.freq_shift: ", cfg.data.dataset.freq_shift)
        print("data.dataset.time_masking: ", cfg.data.dataset.time_masking)

        for i, snr in enumerate(snr_range):

            pos_snr = snr * -1
            if i < len(snr_range) - 1:
                next_snr = snr_range[i + 1]
                neg_snr = random.randint(snr, next_snr) * -1
            else:
                neg_snr = pos_snr

            cfg.data.dataset.pos_snr = pos_snr
            cfg.data.dataset.neg_snr = neg_snr
            cfg.data.dataset.snr = pos_snr
            cfg.data.dataset.name_val = [f"mix_val"]
            cfg.data.dataset.ground_truths_val = [os.path.join(val_dataset_dir, f"snr_-{snr}_val.txt")]

            # stage1 simple disturbance
            cfg.trainer.max_epochs = 5
            cfg.data.dataset.num_lines_type = 'S'
            cfg.data.dataset.pos_intermittency_on_prob = 0.9
            cfg.data.dataset.neg_intermittency_on_prob = 0.8
            cfg.data.dataset.pos_jitter_prob = 0.05
            cfg.data.dataset.neg_jitter_prob = 0.1

            dataset = build_dataset(cfg)
            trainer = build_trainer(cfg)
            fit_and_save(trainer, task, dataset, cfg)

            # stage2 complex disturbance
            cfg.trainer.max_epochs = 35
            cfg.data.dataset.num_lines_type = 'L'
            cfg.data.dataset.pos_intermittency_on_prob = 0.8
            cfg.data.dataset.neg_intermittency_on_prob = 0.75
            cfg.data.dataset.pos_jitter_prob = 0.1
            cfg.data.dataset.neg_jitter_prob = 0.15

            dataset = build_dataset(cfg)
            trainer = build_trainer(cfg)
            fit_and_save(trainer, task, dataset, cfg)

        cfg.data.dataset.random_snr = True
        cfg.trainer.max_epochs = 50
        cfg.data.dataset.num_lines_type = 'L'
        cfg.data.dataset.name_val = [f"mix_val" for snr in snr_range]
        cfg.data.dataset.ground_truths_val = [os.path.join(val_dataset_dir, f"snr_-{snr}_val.txt") for snr in snr_range]
        cfg.data.dataset.pos_intermittency_on_prob = 0.8
        cfg.data.dataset.neg_intermittency_on_prob = 0.7
        cfg.data.dataset.pos_jitter_prob = 0.1
        cfg.data.dataset.neg_jitter_prob = 0.15
        dataset = build_dataset(cfg)
        trainer = build_trainer(cfg)
        fit_and_save(trainer, task, dataset, cfg)

    elif cfg.train_type == 'online':

        ##### mix simalute training #####
        cfg.data.dataset.Online = True
        cfg.data.dataset.Generate = False
        task = build_task(cfg)
        dataset_dir = '/workplace/exp_lite/data/simulate_data_v2'
        val_dataset_dir = '/workplace/exp_lite/data/simulate_data_train_only_intermittency'
        snr_range = [12, 14, 16, 20, 22, 24]
        cfg.trainer.max_epochs = 20
        for snr in snr_range:
            ### stage1 simple distubance default
            print(f"Training with dataset: {snr}")
            cfg.data.dataset.name = [f"snr_-{snr}"]
            cfg.data.dataset.ground_truths = [os.path.join(dataset_dir, f"snr_--{snr}.txt")]
            cfg.data.dataset.name_val = [f"snr_-{snr}_val"]
            cfg.data.dataset.ground_truths_val = [os.path.join(val_dataset_dir, f"snr_-{snr}_val.txt")]
            cfg.data.pipeline.augment_add_Intermittency.on_prob = 0.9
            cfg.data.pipeline.augment_add_FrequencyShift.shift_prob = 0.01
            cfg.trainer.max_epochs += 5

            dataset = build_dataset(cfg)
            trainer = build_trainer(cfg)
            fit_and_save(trainer, task, dataset, cfg)

            ### stage2 complex distubance
            cfg.data.pipeline.augment_add_Intermittency.on_prob = 0.8
            cfg.data.pipeline.augment_add_FrequencyShift.shift_prob = 0.05
            cfg.trainer.max_epochs += 5
            dataset = build_dataset(cfg)
            trainer = build_trainer(cfg)
            trainer.fit(task, datamodule=dataset)
        
        print(f"MixTraining") 
        cfg.trainer.max_epochs += 10
        cfg.data.dataset.name = [f"mix" for snr in snr_range]
        cfg.data.dataset.ground_truths = [os.path.join(dataset_dir, f"snr_--{snr}.txt") for snr in snr_range]
        cfg.data.dataset.name_val = [f"mix_val" for snr in snr_range]
        cfg.data.dataset.ground_truths_val = [os.path.join(val_dataset_dir, f"snr_-{snr}_val.txt") for snr in snr_range]
        cfg.data.pipeline.augment_add_Intermittency.on_prob = 0.7
        cfg.data.pipeline.augment_add_FrequencyShift.shift_prob = 0.1    
        dataset = build_dataset(cfg)
        trainer = build_trainer(cfg)
        fit_and_save(trainer, task, dataset, cfg)
        
    elif cfg.train_type == 'offline':

        cfg.data.dataset.Online = False
        cfg.data.dataset.Generate = False
        if _is_freq_line_v3(cfg):
            # Offline H0 samples are supplied by generated, explicit manifests;
            # do not synthesize extra noise-only examples in __getitem__.
            cfg.data.dataset.allow_noise_only = False
            cfg.data.dataset.h0_ratio = 0.0
            cfg.data.dataset.offline_h0_enabled = bool(cfg.get("offline_h0_enabled", True))
            cfg.data.dataset.offline_h0_ratio = float(cfg.get("offline_h0_ratio", 0.10))
            if cfg.data.dataset.offline_h0_enabled:
                h0_dir = str(cfg.get("curriculum_h0_dir", ""))
                h0_template = str(cfg.get("curriculum_h0_manifest_template", "h0_gt_-{snr}.txt"))
                offline_snrs = [int(item) for item in cfg.get("curriculum", {}).get("snrs", [20, 22, 24, 26, 28])]
                cfg.data.dataset.offline_h0_ground_truths = [
                    os.path.join(h0_dir, h0_template.format(snr=snr))
                    for snr in offline_snrs
                ]
            print(
                "FreqLine offline H0: "
                f"h0_enabled={cfg.data.dataset.offline_h0_enabled} "
                f"requested_h0_ratio={cfg.data.dataset.offline_h0_ratio} "
                "source=generated_manifest"
            )
        task = build_task(cfg)
        dataset_dir = '/workplace/exp_lite/data/simulate_offline'
        val_dataset_dir = '/workplace/exp_lite/data/simulate_data_test_frame256'
        snr_range = [20, 22, 24, 26, 28]
        if _is_freq_line_v3(cfg):
            _set_fixed_freq_validation(cfg, val_dataset_dir, snr_range)
            cfg.curriculum_train_dir = dataset_dir
            cfg.data.dataset.name = [f"snr_-{snr_range[0]}"]
            cfg.data.dataset.ground_truths = [os.path.join(dataset_dir, f"gt_-{snr_range[0]}.txt")]
            cfg.data.dataset.Online = False
            cfg.data.dataset.Generate = False
            cfg.data.dataset.random_snr = False
            cfg.data.dataset.num_lines_type = "L"
            cfg.data.dataset.snr = -snr_range[0]
            cfg.trainer.max_epochs = int(cfg.get("freq_line_v3_max_epochs", 60))
            dataset = build_dataset(cfg)
            trainer = build_trainer(cfg)
            _freq_line_v3_curriculum(cfg, task, dataset, trainer)
            return
        cfg.trainer.max_epochs = 40
        for snr in snr_range:

            print(f"Training with dataset: -{snr}")
            cfg.data.dataset.name = [f"snr_-{snr}"]
            cfg.data.dataset.ground_truths = [os.path.join(dataset_dir, f"gt_-{snr}.txt")]
            if not _is_freq_line_v3(cfg):
                cfg.data.dataset.name_val = [f"snr_-{snr}_val"]
                cfg.data.dataset.ground_truths_val = [os.path.join(val_dataset_dir, f"snr_-{snr}_val.txt")]

            dataset = build_dataset(cfg)
            trainer = build_trainer(cfg)
            fit_and_save(trainer, task, dataset, cfg)

        print(f"MixTraining") 
        cfg.trainer.max_epochs = 50
        cfg.data.dataset.name = [f"mix" for snr in snr_range]
        cfg.data.dataset.ground_truths = [os.path.join(dataset_dir, f"gt_-{snr}.txt") for snr in snr_range]
        if _is_freq_line_v3(cfg):
            # Keep the same named SNR populations for the mixed-data stage so
            # per-SNR diagnostics and the global checkpoint monitor remain
            # comparable with the preceding offline stages.
            _set_fixed_freq_validation(cfg, val_dataset_dir, snr_range)
        else:
            cfg.data.dataset.name_val = [f"mix_val" for snr in snr_range]
            cfg.data.dataset.ground_truths_val = [os.path.join(val_dataset_dir, f"snr_-{snr}_val.txt") for snr in snr_range]
        dataset = build_dataset(cfg)
        trainer = build_trainer(cfg)
        fit_and_save(trainer, task, dataset, cfg)

    elif cfg.train_type == 'jtc_fine_tune':
        
        if cfg.pseudo:
            
            task = build_task(cfg)

            # pseudo training for one epoch
            cfg.data.dataset.ground_truths = ['/workplace/exp_lite/data/jtc_line_spec/jtc_line_pgl_pseudo.txt']
            cfg.data.dataset.ground_truths_val = ['/workplace/exp_lite/data/jtc_line_spec/test_jtc_strong.txt']

            cfg.trainer.max_epochs = 1
            dateset = build_dataset(cfg)  # 构建数据集
            trainer = build_trainer(cfg)  # 构建训练器
            trainer.fit(task, datamodule=dateset)

            cfg.data.dataset.ground_truths = ['/workplace/exp_lite/data/jtc_line_spec/jtc_line_0923_strong.txt']
            cfg.trainer.max_epochs = 60
            dateset = build_dataset(cfg)  # 构建数据集
            trainer = build_trainer(cfg)  # 构建训练器
            trainer.fit(task, datamodule=dateset)            
                     
        else:

            dateset = build_dataset(cfg)  # 构建数据集
            task = build_task(cfg)
            trainer = build_trainer(cfg)  # 构建训练器
            trainer.fit(task, datamodule=dateset)

    elif cfg.train_type == 'mix_real':

       ##### mix simalute training #####
        cfg.data.dataset.Online = True
        cfg.data.dataset.Generate = True
        cfg.data.dataset.has_valid = True
        task = build_task(cfg)
        snr_range = [12, 16, 20, 24, 28]
        cfg.data.dataset.random_snr = False
        cfg.data.dataset.time_masking = True
        cfg.data.dataset.strong_weak = False
        cfg.data.dataset.len_each_epoch = 5400

        for snr in snr_range:
            
            cfg.trainer.max_epochs = 5
            ### stage1 simple distubance default
            cfg.data.dataset.snr = snr * -1
            cfg.data.dataset.num_lines_type = 'S'
            cfg.data.dataset.intermittency_on_prob = 0.9
            cfg.data.dataset.jitter_prob = 0.05
            
            dataset = build_dataset(cfg)
            trainer = build_trainer(cfg)
            trainer.fit(task, datamodule=dataset)

            ### stage2 complex distubance
            cfg.trainer.max_epochs = 20
            cfg.data.dataset.num_lines_type = 'L'
            cfg.data.dataset.intermittency_on_prob = 0.8
            cfg.data.dataset.jitter_prob = 0.1
            dataset = build_dataset(cfg)
            trainer = build_trainer(cfg)
            trainer.fit(task, datamodule=dataset)
        
        print(f"MixTraining")
        cfg.data.dataset.random_snr = True
        cfg.trainer.max_epochs = 60
        cfg.data.dataset.num_lines_type = 'L'
        cfg.data.dataset.intermittency_on_prob = 0.7
        cfg.data.dataset.jitter_prob = 0.2
        dataset = build_dataset(cfg)
        trainer = build_trainer(cfg)
        trainer.fit(task, datamodule=dataset)

    elif cfg.train_type == 'online_mixnoise':

        ##### online_ger training mixing noise #####
        cfg.data.dataset.Online = True
        cfg.data.dataset.Generate = True
        cfg.data.dataset.has_valid = True
        cfg.data.dataset.random_snr = False
        cfg.data.dataset.time_masking = True
        cfg.data.dataset.strong_weak = False
        task = build_task(cfg)
        snr_range1 = [10, 12, 14, 16, 18, 20]
        cfg.data.dataset.snr_range = [-20, -10]
        val_dataset_dir = '/workplace/exp_lite/data/simulate_data_train_add_freqshfit'

        for snr in snr_range1:
            
            cfg.data.dataset.mix_noise = True
            cfg.trainer.max_epochs = 10
            ### stage1 simple distubance default
            cfg.data.dataset.snr = snr * -1
            cfg.data.dataset.name_val = [f"mix_val"]
            cfg.data.dataset.num_lines_type = 'S'
            cfg.data.dataset.ground_truths_val = [os.path.join(val_dataset_dir, f"snr_-{snr}_val.txt")]
            cfg.data.dataset.intermittency_on_prob = 0.9
            cfg.data.dataset.jitter_prob = 0.05
            
            dataset = build_dataset(cfg)
            trainer = build_trainer(cfg)
            trainer.fit(task, datamodule=dataset)

            ### stage2 complex distubance
            cfg.trainer.max_epochs = 25
            cfg.data.dataset.num_lines_type = 'L'
            cfg.data.dataset.intermittency_on_prob = 0.8
            cfg.data.dataset.jitter_prob = 0.1
            dataset = build_dataset(cfg)
            trainer = build_trainer(cfg)
            trainer.fit(task, datamodule=dataset)
 

        print(f"MixTraining")
        cfg.data.dataset.random_snr = True
        cfg.trainer.max_epochs = 40
        cfg.data.dataset.num_lines_type = 'L'
        cfg.data.dataset.name_val = [f"mix_val" for snr in snr_range1]
        cfg.data.dataset.ground_truths_val = [os.path.join(val_dataset_dir, f"snr_-{snr}_val.txt") for snr in snr_range1]
        cfg.data.dataset.intermittency_on_prob = 0.7
        cfg.data.dataset.jitter_prob = 0.2
        dataset = build_dataset(cfg)
        trainer = build_trainer(cfg)
        trainer.fit(task, datamodule=dataset)
