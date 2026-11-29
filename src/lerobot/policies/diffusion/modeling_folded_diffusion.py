import math

import einops
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from torchvision.models.swin_transformer import ShiftedWindowAttention, SwinTransformerBlock

from ..act.modeling_act import ACTSinusoidalPositionEmbedding2d
from .configuration_diffusion import DiffusionConfig
from .configuration_folded_diffusion import FoldedDiffusionConfig
from .modeling_diffusion import DiffusionModel, DiffusionPolicy, DiffusionRgbBackbone, SpatialSoftmax


def fold_camera_features(features: Tensor) -> Tensor:
    """Pack the two scaled diagonal quadrant sums along height, as in FoldedACT."""
    height, width = features.shape[-2:]
    if height % 2 or width % 2:
        features = F.pad(features, (0, width % 2, 0, height % 2))
    top, bottom = features.chunk(2, dim=-2)
    top_left, top_right = top.chunk(2, dim=-1)
    bottom_left, bottom_right = bottom.chunk(2, dim=-1)
    return torch.cat((top_left + bottom_right, top_right + bottom_left), dim=-2) / math.sqrt(2)


class SwinAttentionOnlyBlock(nn.Module):
    """Shifted-window attention with a residual connection and no MLP."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = ShiftedWindowAttention(dim=channels, num_heads=8, window_size=[4, 4], shift_size=[2, 2])

    def forward(self, grid: Tensor) -> Tensor:
        return grid + self.attn(self.norm1(grid))


class FoldedDiffusionRgbEncoder(nn.Module):
    """Encode camera grids into one conditioning vector per camera group and timestep."""

    def __init__(self, config: FoldedDiffusionConfig) -> None:
        super().__init__()
        self.camera_groups = config.camera_groups
        self.early_overlay = config.camera_overlay and config.early_camera_overlay
        self.spatial_folding = config.spatial_folding
        num_streams = len(self.camera_groups) if self.early_overlay else len(config.image_features)
        num_backbones = num_streams if config.use_separate_rgb_encoder_per_camera else 1
        self.backbones = nn.ModuleList(
            DiffusionRgbBackbone(config, num_stacked_views=2 if self.early_overlay else 1)
            for _ in range(num_backbones)
        )
        channels, height, width = self.backbones[0].feature_map_shape
        self.swin_blocks = nn.ModuleList()
        if config.use_swin:
            self.position = ACTSinusoidalPositionEmbedding2d(channels // 2)
            for _ in range(num_streams if config.sep_swin_for_views else 1):
                block = (
                    SwinAttentionOnlyBlock(channels)
                    if config.swin_mlp_ratio == 0
                    else SwinTransformerBlock(
                        dim=channels,
                        num_heads=8,
                        window_size=[4, 4],
                        shift_size=[2, 2],
                        mlp_ratio=config.swin_mlp_ratio,
                    )
                )
                self.swin_blocks.append(block)

        if self.spatial_folding:
            height, width = height + height % 2, (width + 1) // 2
        num_keypoints = config.spatial_softmax_num_keypoints
        group_dim = 2 * num_keypoints
        self.feature_dim = group_dim * len(self.camera_groups)
        self.pools = nn.ModuleList(
            nn.Sequential(
                SpatialSoftmax((channels, height, width), num_kp=num_keypoints),
                nn.Flatten(start_dim=1),
                nn.Linear(group_dim, group_dim),
                nn.ReLU(),
            )
            for _ in range(len(self.camera_groups) if config.use_separate_rgb_encoder_per_camera else 1)
        )

    def forward(self, images: Tensor) -> Tensor:
        batch_size, obs_steps = images.shape[:2]
        camera_inputs = einops.rearrange(images, "b s n ... -> n (b s) ...").unbind(0)
        if self.early_overlay:
            camera_inputs = tuple(
                torch.cat([camera_inputs[index] for index in group], dim=1) for group in self.camera_groups
            )
        if len(self.backbones) == 1:
            grids = self.backbones[0](torch.cat(camera_inputs, dim=0)).chunk(len(camera_inputs), dim=0)
        else:
            grids = tuple(
                backbone(camera) for backbone, camera in zip(self.backbones, camera_inputs, strict=True)
            )

        if self.swin_blocks:
            position = self.position(grids[0]).to(grids[0])
            grids = tuple(
                self.swin_blocks[0 if len(self.swin_blocks) == 1 else index](
                    (grid + position).movedim(1, -1)
                ).movedim(-1, 1)
                for index, grid in enumerate(grids)
            )
        if not self.early_overlay:
            grids = tuple(
                grids[group[0]]
                if len(group) == 1
                else torch.stack([grids[index] for index in group]).sum(dim=0) / math.sqrt(len(group))
                for group in self.camera_groups
            )
        if self.spatial_folding:
            grids = tuple(fold_camera_features(grid) for grid in grids)
        features = [
            self.pools[0 if len(self.pools) == 1 else index](grid) for index, grid in enumerate(grids)
        ]
        return torch.cat(features, dim=-1).reshape(batch_size, obs_steps, self.feature_dim)


class FoldedDiffusionModel(DiffusionModel):
    config: FoldedDiffusionConfig

    def _configure_rgb_encoder(self) -> int:
        self.folded_rgb_encoder = FoldedDiffusionRgbEncoder(self.config)
        return self.folded_rgb_encoder.feature_dim

    def _encode_images(self, images: Tensor) -> Tensor:
        return self.folded_rgb_encoder(images)


class FoldedDiffusionPolicy(DiffusionPolicy):
    """DiffusionPolicy with optional spatial folding, camera overlay, and Swin attention."""

    config_class = FoldedDiffusionConfig
    name = "folded_diffusion"

    def _make_diffusion_model(self, config: DiffusionConfig) -> DiffusionModel:
        if not isinstance(config, FoldedDiffusionConfig):
            raise TypeError("FoldedDiffusionPolicy requires FoldedDiffusionConfig.")
        if config.image_features and (config.use_swin or config.spatial_folding or config.camera_overlay):
            return FoldedDiffusionModel(config)
        return super()._make_diffusion_model(config)


FoldedDifusionPolicy = FoldedDiffusionPolicy
