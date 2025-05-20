import torch.nn as nn


def reset_model(model: nn.Module, top=True):
    if top:
        print("resetting weights of model:")
        print(model)

    for layer in model.children():
        if hasattr(layer, "reset_parameters"):
            layer.reset_parameters()
        else:
            if hasattr(layer, "children"):
                reset_model(layer, top=False)
            else:
                print(f"{layer} cannot be reset")
