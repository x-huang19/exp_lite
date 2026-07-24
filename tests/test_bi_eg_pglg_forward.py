import torch

from src.model.BiEGPGLGNetLite import BiEGPGLGNetLite, BiEGPGLGNetLiteConfig


def test_lite_forward_shapes_and_inference_consistency():
    model = BiEGPGLGNetLite(BiEGPGLGNetLiteConfig(frame_num_max=16, freq_num=32))
    x = torch.randn(2, 1, 16, 32)
    label = torch.zeros(2, 1, 16, 32)
    outputs = model(x)
    assert outputs["seg"].shape == (2, 1, 16, 32)
    _, _, _, inferred = model.forward_inference(x, label, return_features=True)
    assert torch.allclose(outputs["seg"], inferred["seg"])

