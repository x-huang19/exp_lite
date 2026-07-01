import torch
import torch.nn.functional as F


def ensure_b1tf(mask: torch.Tensor) -> torch.Tensor:
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    if mask.dim() != 4:
        raise ValueError(f"Expected target [B,T,F] or [B,1,T,F], got {tuple(mask.shape)}")
    if mask.shape[1] != 1:
        mask = mask[:, :1]
    return mask.float()


def build_centerline_target(mask: torch.Tensor, mode: str = "from_mask") -> torch.Tensor:
    mask = ensure_b1tf(mask)
    mode = (mode or "from_mask").lower()
    if mode in {"use_label", "from_mask", "none"}:
        return (mask > 0.5).float()
    return (mask > 0.5).float()


def build_distance_map(mask: torch.Tensor, max_radius: int = 16) -> torch.Tensor:
    mask = ensure_b1tf(mask)
    pos = (mask > 0.5).float()
    if pos.sum() == 0:
        return torch.ones_like(pos)

    covered = pos
    distance = torch.ones_like(pos)
    for radius in range(1, max_radius + 1):
        dilated = F.max_pool2d(pos, kernel_size=radius * 2 + 1, stride=1, padding=radius)
        band = (dilated > 0.0).float() * (covered <= 0.0).float()
        distance = torch.where(band > 0.0, distance.new_full((), radius / max_radius), distance)
        covered = torch.maximum(covered, band)
    distance = torch.where(pos > 0.0, torch.zeros_like(distance), distance)
    return distance.clamp(0.0, 1.0)
