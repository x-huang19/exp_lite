import argparse

import torch
import torch.nn as nn

from src.model.FLDNet import FLDNetModel, FLDNetModelConfig


class FLDNetOnnxWrapper(nn.Module):
    def __init__(self, checkpoint: str, model_type: str):
        super().__init__()
        cfg = FLDNetModelConfig(model_type=model_type)
        self.model = FLDNetModel.build(cfg, checkpoint)
        self.model.encoder.prepare_for_onnx_export()

    def forward(self, x):
        y = self.model.encoder(x)
        return torch.sigmoid(y)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-type", default="FLDNet")
    parser.add_argument("--input-shape", type=int, nargs=4, default=[1, 1, 64, 256])
    parser.add_argument("--opset", type=int, default=13)
    args = parser.parse_args()

    model = FLDNetOnnxWrapper(args.checkpoint, args.model_type)
    dummy_input = torch.randn(*args.input_shape, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        args.output,
        opset_version=args.opset,
        input_names=["input"],
        output_names=["output"],
    )


if __name__ == "__main__":
    main()
