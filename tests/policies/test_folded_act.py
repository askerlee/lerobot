import math
from pathlib import Path

import pytest
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import get_policy_class, make_policy_config, make_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_IMAGES


def test_fold_camera_features_on_odd_grid() -> None:
    from lerobot.policies.act.modeling_folded_act import fold_camera_features

    features = torch.arange(1, 10, dtype=torch.float32).reshape(1, 1, 3, 3)
    expected = torch.tensor([[[[10.0, 2.0], [4.0, 5.0], [10.0, 8.0], [6.0, 0.0]]]]) / math.sqrt(2)
    torch.testing.assert_close(fold_camera_features(features), expected)


@pytest.mark.parametrize("mode", ["plain", "early", "late"])
def test_folded_act_training_and_rollout(mode: str, tmp_path: Path) -> None:
    from lerobot.policies.act.configuration_folded_act import FoldedACTConfig
    from lerobot.policies.act.modeling_folded_act import FoldedACTPolicy

    cameras = [f"{OBS_IMAGES}.camera_{view}" for view in ("right", "left", "front", "top")]
    if mode != "late":
        cameras = cameras[:2]
    config = make_policy_config(
        "folded_act",
        device="cpu",
        input_features={key: PolicyFeature(FeatureType.VISUAL, (3, 65, 65)) for key in cameras},
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (2,))},
        pretrained_backbone_weights=None,
        chunk_size=4,
        n_action_steps=2,
        dim_model=32,
        n_heads=4,
        dim_feedforward=64,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_vae_encoder_layers=1,
        spatial_folding=mode != "plain",
        camera_overlay=mode != "plain",
        early_camera_overlay=mode == "early",
        four_cams_overlay_ablation="alt-sum" if mode == "late" else None,
        swin_after_tokenization=mode == "late",
        swin_before_folding=mode == "early",
        sep_swin_for_views=mode == "late",
        **({"swin_mlp_ratio": 4.0} if mode == "early" else {}),
    )
    assert isinstance(config, FoldedACTConfig)
    assert config.swin_mlp_ratio == (4.0 if mode == "early" else 0.0)
    policy_class = get_policy_class(config.type)
    assert policy_class is FoldedACTPolicy
    make_pre_post_processors(config, pretrained_path=None)
    policy = policy_class(config)
    assert policy.model.backbone.conv1.in_channels == (6 if mode == "early" else 3)
    assert len(policy.model.view_swin_blocks) == (4 if mode == "late" else 0)
    if mode == "late":
        assert config.camera_groups == ((3, 2, 0), (1,))

    observations = {key: torch.randn(1, 3, 65, 65) for key in cameras}
    batch = {
        **observations,
        ACTION: torch.randn(1, 4, 2),
        "action_is_pad": torch.tensor([[False, False, False, True]]),
    }
    loss, _ = policy(batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert policy.model.backbone.conv1.weight.grad is not None

    chunk = policy.eval().predict_action_chunk(observations)
    assert chunk.shape == (1, 4, 2)
    torch.testing.assert_close(policy.select_action(observations), chunk[:, 0])
    if mode == "late":
        policy.save_pretrained(tmp_path)
        restored = FoldedACTPolicy.from_pretrained(tmp_path)
        torch.testing.assert_close(restored.predict_action_chunk(observations), chunk)
