import torch

print("Available GPUs:", torch.cuda.device_count())
print(torch.cuda.is_available())