#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import pytest
import torch

from lerobot.policies.common.camera_folding import SwinAttentionOnlyBlock
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, VLAFlowMatching


@pytest.mark.parametrize("resize", [(4, 4), None])
def test_prepare_images_normalizes_uint8_inputs_before_resizing(resize):
    policy = SimpleNamespace(
        config=SimpleNamespace(
            image_features={"observation.images.camera": object()},
            resize_imgs_with_padding=resize,
            empty_cameras=0,
            camera_overlay=False,
        )
    )
    image = torch.tensor([[[[0, 255], [128, 64]]]], dtype=torch.uint8).repeat(1, 3, 1, 1)

    images, image_masks = SmolVLAPolicy.prepare_images(policy, {"observation.images.camera": image})

    assert images[0].dtype == torch.float32
    assert images[0].min() >= -1.0
    assert images[0].max() <= 1.0
    assert image_masks[0].tolist() == [True]
    if resize is None:
        torch.testing.assert_close(images[0], image.float() / 255.0 * 2.0 - 1.0)


def test_overlay_and_fold_projected_camera_tokens():
    model = VLAFlowMatching.__new__(VLAFlowMatching)
    torch.nn.Module.__init__(model)
    model.config = SmolVLAConfig(device="cpu", camera_overlay=True, spatial_folding=True)
    model.vlm_with_expert = SimpleNamespace(embed_image=torch.nn.Identity())
    model.camera_swin = None
    first = torch.arange(4, dtype=torch.float32).reshape(1, 4, 1).expand(3, -1, -1)
    second = torch.full_like(first, 2)
    masks = [torch.tensor([True, True, False]), torch.tensor([True, False, False])]

    [(tokens, mask)] = list(model._image_tokens([first, second], masks))

    expected = torch.tensor([7 / 2, 3 / 2**0.5, 0])[:, None, None].expand(3, 2, 1)
    torch.testing.assert_close(tokens, expected)
    assert mask.tolist() == [True, True, False]


def test_overlay_preserves_configured_camera_slots():
    keys = [f"observation.images.camera_{index}" for index in range(4)]
    policy = SimpleNamespace(
        config=SimpleNamespace(
            image_features=dict.fromkeys(keys),
            resize_imgs_with_padding=None,
            empty_cameras=0,
            camera_overlay=True,
        )
    )
    first = torch.ones(1, 3, 4, 4)
    second = torch.full((1, 3, 8, 8), 0.5)

    images, masks = SmolVLAPolicy.prepare_images(policy, {keys[1]: first, keys[2]: second})

    assert [mask.item() for mask in masks] == [False, True, True, False]
    torch.testing.assert_close(images[0], torch.full_like(first, -1))
    torch.testing.assert_close(images[1], first)
    torch.testing.assert_close(images[2], torch.zeros_like(second))
    torch.testing.assert_close(images[3], torch.full_like(second, -1))


@pytest.mark.parametrize("folded", [False, True])
def test_prefix_runs_swin_per_view_before_overlay(folded):
    model = VLAFlowMatching.__new__(VLAFlowMatching)
    torch.nn.Module.__init__(model)
    model.config = SmolVLAConfig(
        device="cpu", camera_overlay=folded, spatial_folding=folded, swin_before_overlay=folded
    )
    model.vlm_with_expert = SimpleNamespace(
        embed_image=torch.nn.Identity(),
        embed_language_tokens=torch.nn.Embedding(4, 8),
        vlm=SimpleNamespace(device=torch.device("cpu")),
    )
    model.camera_swin = SwinAttentionOnlyBlock(8, 2, [4, 4], [2, 2]) if folded else None
    model.state_proj = torch.nn.Linear(8, 8)
    model.add_image_special_tokens = True
    model.global_image_start_token = torch.tensor([0, 1])
    model.image_end_token = torch.tensor([0])
    model.prefix_length = -1
    images = [torch.randn(2, 64, 8) for _ in range(2)]
    img_masks = [torch.tensor([True, False])] * 2
    swin_inputs = []
    if model.camera_swin is not None:
        model.camera_swin.register_forward_pre_hook(lambda module, inputs: swin_inputs.append(inputs[0]))

    embs, pad_masks, att_masks = model.embed_prefix(
        images, img_masks, torch.tensor([[2], [3]]), torch.ones(2, 1, dtype=torch.bool), torch.zeros(2, 8)
    )

    image_length = 32 + 3 if folded else 2 * (64 + 3)
    assert embs.shape == (2, image_length + 2, 8)
    assert pad_masks[0].all()
    assert pad_masks[1, -2:].all()
    assert att_masks[:, -1].all() and not att_masks[:, :-1].any()
    if model.camera_swin is not None:
        assert len(swin_inputs) == 2
        for grid, image in zip(swin_inputs, images, strict=True):
            torch.testing.assert_close(grid.flatten(1, 2), image)
        assert not pad_masks[1, :image_length].any()
        embs[0, :image_length].sum().backward()
        assert model.camera_swin.attn.qkv.weight.grad.abs().sum() > 0
    else:
        assert pad_masks[1, :image_length].sum() == 6
        torch.testing.assert_close(embs[:, 2:66], images[0] * 8**0.5)
