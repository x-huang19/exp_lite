import sys
from pathlib import Path

try:
    import torch
except ModuleNotFoundError as e:
    raise SystemExit(
        "This demo requires PyTorch. Run inside your docker env with torch installed."
    ) from e

# ensure repo root in PYTHONPATH
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.model.FLDNet import FLDNetModel, FLDNetModelConfig


def main():
    # same I/O contract as original FLDNetModel:
    # x: (B, 1, T, F), label: (B, 1, T, F)
    B, T, F = 2, 500, 256

    for model_type in ("FLDNet", "DualBranchFLDNet"):
        cfg = FLDNetModelConfig(
            model_type=model_type,
            frame_num_max=256,
            freq_num=256,
            is_random_length_train=False,
            # DualBranchFLDNet expects 1-channel in/out
            cnn_input_channel=1,
            out_channels=1,
            upsampletype="carafe",
        )
        model = FLDNetModel(cfg)
        model.eval()

        x = torch.randn(B, 1, T, F)
        label = torch.rand(B, 1, T, F)

        with torch.no_grad():
            ls_loss, loss = model(x, label)
        print(f"model_type={model_type} ls_loss={float(ls_loss):.6f} loss={float(loss):.6f}")


if __name__ == "__main__":
    main()

