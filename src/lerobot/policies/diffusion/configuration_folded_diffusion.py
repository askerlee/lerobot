from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.utils.constants import OBS_IMAGES

from .configuration_diffusion import DiffusionConfig


@PreTrainedConfig.register_subclass("folded_diffusion")
@dataclass
class FoldedDiffusionConfig(DiffusionConfig):
    """Diffusion with FoldedACT-style visual conditioning.

    Attention-only Swin (`swin_mlp_ratio=0.0`) runs on the ResNet feature grid before
    overlay and folding by default; set `swin_mlp_ratio > 0` to include the Swin MLP,
    or disable both Swin switches to omit Swin entirely.
    Late overlay sums grids; early overlay stacks the RGB channels before ResNet.
    """

    spatial_folding: bool = False
    swin_after_tokenization: bool = True
    swin_before_folding: bool = False
    camera_overlay: bool = False
    four_cams_overlay_ablation: str | None = None
    early_camera_overlay: bool = False
    sep_swin_for_views: bool = False
    swin_mlp_ratio: float = 0.0

    @property
    def use_swin(self) -> bool:
        return bool(self.image_features) and (
            self.swin_after_tokenization or (self.spatial_folding and self.swin_before_folding)
        )

    @property
    def camera_groups(self) -> tuple[tuple[int, ...], ...]:
        keys = tuple(self.image_features)
        if self.four_cams_overlay_ablation == "alt-sum":
            return (
                tuple(keys.index(f"{OBS_IMAGES}.camera_{view}") for view in ("top", "front", "right")),
                (keys.index(f"{OBS_IMAGES}.camera_left"),),
            )
        group_size = 2 if self.camera_overlay else 1
        indices = tuple(range(len(keys)))
        return tuple(indices[start : start + group_size] for start in range(0, len(indices), group_size))

    def validate_features(self) -> None:
        super().validate_features()
        if self.swin_mlp_ratio < 0:
            raise ValueError("swin_mlp_ratio must be non-negative.")
        if self.sep_swin_for_views and not self.use_swin:
            raise ValueError("Separate Swin blocks require Swin and at least one input camera.")
        if self.camera_overlay:
            if len(self.image_features) not in (2, 4):
                raise ValueError("Camera overlay requires two or four input cameras.")
            if not self.early_camera_overlay and not self.use_swin:
                raise ValueError("Late camera overlay requires Swin.")
        if self.four_cams_overlay_ablation not in (None, "alt-sum"):
            raise ValueError("four_cams_overlay_ablation must be None or 'alt-sum'.")
        if self.four_cams_overlay_ablation == "alt-sum" and (
            not self.camera_overlay
            or self.early_camera_overlay
            or set(self.image_features)
            != {f"{OBS_IMAGES}.camera_{view}" for view in ("top", "front", "left", "right")}
        ):
            raise ValueError("alt-sum requires post-Swin overlay with top, front, left, and right cameras.")
