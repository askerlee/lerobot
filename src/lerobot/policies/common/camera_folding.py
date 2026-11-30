import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from torchvision.models.swin_transformer import ShiftedWindowAttention


def fold_camera_features(features: Tensor) -> Tensor:
    """Pack two scaled diagonal quadrant sums along height."""
    height, width = features.shape[-2:]
    if height % 2 or width % 2:
        features = F.pad(features, (0, width % 2, 0, height % 2))
    top, bottom = features.chunk(2, dim=-2)
    top_left, top_right = top.chunk(2, dim=-1)
    bottom_left, bottom_right = bottom.chunk(2, dim=-1)
    return torch.cat((top_left + bottom_right, top_right + bottom_left), dim=-2) / math.sqrt(2)


class SwinAttentionOnlyBlock(nn.Module):
    """Shifted-window attention with a residual connection and no MLP."""

    def __init__(self, dim: int, num_heads: int, window_size: list[int], shift_size: list[int]) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = ShiftedWindowAttention(
            dim=dim, num_heads=num_heads, window_size=window_size, shift_size=shift_size
        )

    def forward(self, grid: Tensor) -> Tensor:
        return grid + self.attn(self.norm1(grid))
