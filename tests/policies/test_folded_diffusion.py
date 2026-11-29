import math

import pytest
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.diffusion.configuration_folded_diffusion import FoldedDiffusionConfig
from lerobot.policies.factory import get_policy_class, make_policy_config, make_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

CAMERAS = tuple(f"{OBS_IMAGES}.camera_{view}" for view in ("top", "front", "left", "right"))


def test_folded_diffusion_folds_odd_feature_grids() -> None:
    pytest.importorskip("diffusers")
    from lerobot.policies.diffusion.modeling_folded_diffusion import fold_camera_features

    grid = torch.arange(1, 10, dtype=torch.float32).reshape(1, 1, 3, 3)
    expected = torch.tensor([[[[10, 2], [4, 5], [10, 8], [6, 0]]]]) / math.sqrt(2)
    torch.testing.assert_close(fold_camera_features(grid), expected)


@pytest.mark.parametrize("mode", ["late", "early", "alt-sum", "full-swin", "disabled"])
def test_folded_diffusion_training_and_rollout(mode: str) -> None:
    pytest.importorskip("diffusers")
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionModel
    from lerobot.policies.diffusion.modeling_folded_diffusion import (
        FoldedDiffusionModel,
        FoldedDiffusionPolicy,
        FoldedDifusionPolicy,
        SwinAttentionOnlyBlock,
    )

    cameras = CAMERAS if mode == "alt-sum" else CAMERAS[:2]
    config = make_policy_config(
        "folded_diffusion",
        input_features={
            OBS_STATE: PolicyFeature(FeatureType.STATE, (3,)),
            **{camera: PolicyFeature(FeatureType.VISUAL, (3, 96, 96)) for camera in cameras},
        },
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (2,))},
        device="cpu",
        pretrained_backbone_weights=None,
        down_dims=(8,),
        horizon=8,
        n_action_steps=3,
        diffusion_step_embed_dim=8,
        noise_scheduler_type="DDIM",
        num_inference_steps=1,
        spatial_softmax_num_keypoints=2,
        spatial_folding=mode != "disabled",
        camera_overlay=mode in ("late", "early", "alt-sum"),
        early_camera_overlay=mode == "early",
        four_cams_overlay_ablation="alt-sum" if mode == "alt-sum" else None,
        swin_after_tokenization=mode not in ("early", "disabled"),
        sep_swin_for_views=mode == "late",
        **({"swin_mlp_ratio": 4.0} if mode == "full-swin" else {}),
        use_separate_rgb_encoder_per_camera=mode != "early",
    )
    assert isinstance(config, FoldedDiffusionConfig)
    assert get_policy_class(config.type) is FoldedDifusionPolicy is FoldedDiffusionPolicy
    policy = FoldedDiffusionPolicy(config)
    make_pre_post_processors(config)

    batch = {
        OBS_STATE: torch.rand(1, 2, 3),
        ACTION: torch.rand(1, 8, 2),
        "action_is_pad": torch.zeros(1, 8, dtype=torch.bool),
        **{camera: torch.rand(1, 2, 3, 96, 96) for camera in cameras},
    }
    images = torch.stack([batch[camera] for camera in cameras], dim=2)
    if mode == "disabled":
        assert type(policy.diffusion) is DiffusionModel
    else:
        assert isinstance(policy.diffusion, FoldedDiffusionModel)
        encoder = policy.diffusion.folded_rgb_encoder
        if mode == "early":
            assert not encoder.swin_blocks
            conv = encoder.backbones[0].backbone[0]
            assert conv.in_channels == 6
            torch.testing.assert_close(conv.weight[:, :3], conv.weight[:, 3:])
        elif mode == "late":
            assert len(encoder.swin_blocks) == 2
            assert all(isinstance(block, SwinAttentionOnlyBlock) for block in encoder.swin_blocks)
            assert not any("mlp" in name for name, _ in encoder.swin_blocks.named_parameters())
        elif mode == "alt-sum":
            assert encoder.camera_groups == ((0, 1, 3), (2,))
        else:
            assert any("mlp" in name for name, _ in encoder.swin_blocks.named_parameters())

    num_groups = 1 if mode in ("early", "late") else 2
    with torch.no_grad():
        conditioning = policy.diffusion._prepare_global_conditioning({**batch, OBS_IMAGES: images})
    assert conditioning.shape == (1, 2 * (3 + 4 * num_groups))

    loss, _ = policy(batch)
    assert torch.isfinite(loss)
    loss.backward()

    policy.eval()
    assert policy.predict_action_chunk(batch).shape == (1, 3, 2)
    online_batch = {key: batch[key][:, -1] for key in (OBS_STATE, *cameras)}
    assert policy.select_action(online_batch).shape == (1, 2)
