import sys
from pathlib import Path
try:
    import torch
except ModuleNotFoundError as e:
    raise SystemExit(
        "This demo requires PyTorch. Install torch in your environment and re-run."
    ) from e

# 确保项目根目录在PYTHONPATH中，便于直接运行脚本
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.module.DualBranchFLDNet import DualBranchFLDNet, DualBranchFLDNetModuleConfig


def main():
    # 构建默认配置并实例化模型
    cfg = DualBranchFLDNetModuleConfig(upsampletype='bilinear')
    cfg.swin_img_size = (128, 256)
    model = DualBranchFLDNet(cfg)
    cfg_carafe = DualBranchFLDNetModuleConfig(upsampletype='carafe')
    cfg_carafe.swin_img_size =(128, 256)
    model_carafe = DualBranchFLDNet(cfg_carafe)
    model.eval()
    model_carafe.eval()

    # 假设输入为 256x256 单通道图像
    dummy = torch.randn(2, cfg.cnn_input_channel, 128, 256)
    with torch.no_grad():
        out = model.test_forward(dummy)
        out_carafe = model_carafe.test_forward(dummy)
    print(f"[bilinear] Input: {tuple(dummy.shape)}, Output: {tuple(out.shape)}")
    print(f"[carafe]   Input: {tuple(dummy.shape)}, Output: {tuple(out_carafe.shape)}")


if __name__ == "__main__":
    main()
