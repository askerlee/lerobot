import math
from collections.abc import Iterator
from functools import reduce
from operator import add

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from torchvision.models.swin_transformer import ShiftedWindowAttention, SwinTransformerBlock

from .configuration_act import ACTConfig
from .configuration_folded_act import FoldedACTConfig
from .modeling_act import ACT, ACTPolicy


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


class FoldedACT(ACT):
    def __init__(self, config: ACTConfig) -> None:
        if isinstance(config, FoldedACTConfig):
            config.validate_features()
        super().__init__(config)
        self.pre_fold_swin: nn.Module | None = None
        self.view_swin_blocks = nn.ModuleList()
        if not config.image_features:
            return

        early_overlay = (
            isinstance(config, FoldedACTConfig) and config.camera_overlay and config.early_camera_overlay
        )
        if early_overlay:
            self._widen_backbone_conv1()
        self.backbone.to(memory_format=torch.channels_last)
        self.encoder_img_feat_input_proj.to(memory_format=torch.channels_last)

        if isinstance(config, FoldedACTConfig) and config.use_swin:
            num_streams = len(config.camera_groups) if early_overlay else len(config.image_features)
            if config.sep_swin_for_views:
                self.view_swin_blocks.extend(self._make_swin(config) for _ in range(num_streams))
            else:
                self.pre_fold_swin = self._make_swin(config)

    def _widen_backbone_conv1(self) -> None:
        conv = self.backbone.conv1
        if not isinstance(conv, nn.Conv2d):
            raise TypeError(f"Expected Conv2d at backbone.conv1, got {type(conv).__name__}")
        widened = nn.Conv2d(
            conv.in_channels * 2,
            conv.out_channels,
            conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=conv.bias is not None,
            padding_mode=conv.padding_mode,
            device=conv.weight.device,
            dtype=conv.weight.dtype,
        )
        with torch.no_grad():
            widened.weight.copy_(conv.weight.repeat(1, 2, 1, 1) / 2)
            if conv.bias is not None and widened.bias is not None:
                widened.bias.copy_(conv.bias)
        self.backbone.conv1 = widened

    def _make_swin(self, config: FoldedACTConfig) -> nn.Module:
        if config.swin_mlp_ratio == 0:
            return SwinAttentionOnlyBlock(config.dim_model, config.n_heads, [4, 4], [2, 2])
        return SwinTransformerBlock(
            dim=config.dim_model,
            num_heads=config.n_heads,
            window_size=[4, 4],
            shift_size=[2, 2],
            mlp_ratio=config.swin_mlp_ratio,
        )

    def _project_camera_grid(self, images: Tensor) -> Tensor:
        features = self.backbone(images.contiguous(memory_format=torch.channels_last))["feature_map"]
        projected = self.encoder_img_feat_input_proj(features)
        return projected + self.encoder_cam_feat_pos_embed(features).to(projected)

    def _camera_tokens(self, images: list[Tensor]) -> Iterator[tuple[Tensor, Tensor]]:
        config = self.config
        if not isinstance(config, FoldedACTConfig) or not (
            config.use_swin or config.spatial_folding or config.camera_overlay
        ):
            yield from super()._camera_tokens(
                [image.contiguous(memory_format=torch.channels_last) for image in images]
            )
            return

        if config.camera_overlay and config.early_camera_overlay:
            images = [torch.cat([images[index] for index in group], dim=1) for group in config.camera_groups]
        if len(images) > 1 and all(image.shape == images[0].shape for image in images):
            projected_grids = self._project_camera_grid(torch.cat(images)).chunk(len(images))
        else:
            projected_grids = tuple(self._project_camera_grid(image) for image in images)

        grids = []
        for index, grid in enumerate(projected_grids):
            swin = self.view_swin_blocks[index] if self.view_swin_blocks else self.pre_fold_swin
            grids.append(swin(grid.movedim(1, -1)).movedim(-1, 1) if swin is not None else grid)

        if config.camera_overlay and not config.early_camera_overlay:
            grids = [
                reduce(add, (grids[index] for index in group)) / math.sqrt(len(group))
                for group in config.camera_groups
            ]
        for grid in grids:
            positions = self.encoder_cam_feat_pos_embed(grid).to(self.encoder_1d_feature_pos_embed.weight)
            if config.spatial_folding:
                grid = fold_camera_features(grid)
                positions = fold_camera_features(positions)
            yield grid.flatten(2).permute(2, 0, 1), positions.flatten(2).permute(2, 0, 1)


class FoldedACTPolicy(ACTPolicy):
    config_class = FoldedACTConfig
    name = "folded_act"

    def _make_model(self, config: ACTConfig) -> FoldedACT:
        return FoldedACT(config)
