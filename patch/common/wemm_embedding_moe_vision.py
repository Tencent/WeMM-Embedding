# Copyright 2026 The Qwen Team and the HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# http://www.apache.org/licenses/LICENSE-2.0
"""Omni vision computation shared by the sealed BF16 MoE backends."""

from types import MethodType, SimpleNamespace as NS

import torch
import torch.nn.functional as F


def install_vision(visual, vision_config, tp_size, gather):
    """Bind only the vision encoder. The engine owns the entire language model."""
    if vision_config.hidden_act != "gelu_pytorch_tanh":
        raise ValueError("Omni vision requires gelu_pytorch_tanh")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    visual._embedding_views = VisionWeights(vision_config, tp_size, gather)
    visual.forward = MethodType(_vision_forward, visual)


def _vision_forward(self, x, grid_thw):
    return _encode(self._embedding_views.vision(self), x, grid_thw)


class Lookup:
    def __init__(self, weight):
        self.weight = weight

    def __call__(self, indices):
        return F.embedding(indices, self.weight)


class VisionWeights:
    """Create temporary projection views from tensor-parallel vision shards."""

    def __init__(self, config, tp_size, gather):
        if tp_size not in (1, 2, 8):
            raise ValueError("Omni MoE supports TP=1, 2 or 8")
        self.config = config
        self.tp_size = tp_size
        self.gather = gather

    def joined(self, value, dim):
        return (
            value.contiguous()
            if self.tp_size == 1
            else self.gather(value.contiguous(), dim=dim).contiguous()
        )

    def stacked(self, value, sizes, dim):
        expected = sum(sizes) // self.tp_size
        assert value.shape[dim] == expected, (value.shape, dim, sizes, self.tp_size)
        if self.tp_size == 1:
            return value.contiguous()
        assert all(n % self.tp_size == 0 for n in sizes)
        local = value.split([n // self.tp_size for n in sizes], dim=dim)
        return torch.cat([self.joined(part, dim) for part in local], dim=dim)

    def vision(self, module):
        cfg = self.config
        width = cfg.hidden_size
        blocks = []
        for block in module.blocks:
            qkv = getattr(block.attn, "qkv", None)
            if qkv is None:
                qkv = block.attn.qkv_proj
            attn = NS(
                qkv=NS(
                    weight=self.stacked(qkv.weight, [width] * 3, 0),
                    bias=self.stacked(qkv.bias, [width] * 3, 0),
                ),
                proj=NS(
                    weight=self.joined(block.attn.proj.weight, 1),
                    bias=block.attn.proj.bias,
                ),
            )
            fc1 = block.mlp.linear_fc1
            fc2 = block.mlp.linear_fc2
            mlp = NS(
                linear_fc1=NS(
                    weight=self.joined(fc1.weight, 0), bias=self.joined(fc1.bias, 0)
                ),
                linear_fc2=NS(weight=self.joined(fc2.weight, 1), bias=fc2.bias),
            )
            blocks.append(NS(norm1=block.norm1, norm2=block.norm2, attn=attn, mlp=mlp))
        merger = module.merger
        fc1 = merger.linear_fc1
        fc2 = merger.linear_fc2
        merged = NS(
            hidden_size=merger.hidden_size,
            norm=merger.norm,
            linear_fc1=NS(
                weight=self.joined(fc1.weight, 0), bias=self.joined(fc1.bias, 0)
            ),
            linear_fc2=NS(weight=self.joined(fc2.weight, 1), bias=fc2.bias),
        )
        pos = module.pos_embed.weight
        if pos.shape[0] < cfg.num_position_embeddings:
            pos = self.joined(pos, 0)[: cfg.num_position_embeddings]
        # Native vLLM replicates this lookup; SGLang shards its vocabulary.
        assert pos.shape[0] >= cfg.num_position_embeddings
        view = NS(
            config=cfg,
            patch_embed=module.patch_embed,
            pos_embed=Lookup(pos),
            num_grid_per_side=module.num_grid_per_side,
            blocks=blocks,
            merger=merged,
        )
        return view


def position_interpolate(self, grid_thw):
    device = self.pos_embed.weight.device

    idx_list = [[] for _ in range(4)]
    weight_list = [[] for _ in range(4)]

    for _, h, w in grid_thw:
        h_idxs = torch.linspace(0, self.num_grid_per_side - 1, h)
        w_idxs = torch.linspace(0, self.num_grid_per_side - 1, w)

        h_idxs_floor = h_idxs.int()
        w_idxs_floor = w_idxs.int()
        h_idxs_ceil = (h_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)
        w_idxs_ceil = (w_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)

        dh = h_idxs - h_idxs_floor
        dw = w_idxs - w_idxs_floor

        base_h = h_idxs_floor * self.num_grid_per_side
        base_h_ceil = h_idxs_ceil * self.num_grid_per_side

        indices = [
            (base_h[None].T + w_idxs_floor[None]).flatten(),
            (base_h[None].T + w_idxs_ceil[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
        ]

        weights = [
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]

        for i in range(4):
            idx_list[i].extend(indices[i].tolist())
            weight_list[i].extend(weights[i].tolist())

    idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=device)
    weight_tensor = torch.tensor(
        weight_list, dtype=self.pos_embed.weight.dtype, device=device
    )
    pos_embeds = self.pos_embed(idx_tensor).to(device) * weight_tensor[:, :, None]
    patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]

    patch_pos_embeds = patch_pos_embeds.split([h * w for _, h, w in grid_thw])

    patch_pos_embeds_permute = []
    merge_size = self.config.spatial_merge_size
    for pos_embed, (t, h, w) in zip(patch_pos_embeds, grid_thw):
        pos_embed = pos_embed.repeat(t, 1)
        pos_embed = (
            pos_embed.view(
                t, h // merge_size, merge_size, w // merge_size, merge_size, -1
            )
            .permute(0, 1, 3, 2, 4, 5)
            .flatten(0, 4)
        )
        patch_pos_embeds_permute.append(pos_embed)
    patch_pos_embeds = torch.cat(patch_pos_embeds_permute)
    return patch_pos_embeds


def _encode(self, x, grid_thw):
    if isinstance(grid_thw, torch.Tensor):
        grid_thw = grid_thw.tolist()
    cfg = self.config
    weight = self.patch_embed.proj.weight
    dtype = weight.dtype
    x = x.to(device=weight.device, dtype=dtype).view(
        -1, weight.shape[1], *weight.shape[-3:]
    )
    x = F.conv3d(x, weight, self.patch_embed.proj.bias, stride=weight.shape[-3:]).view(
        -1, cfg.hidden_size
    )
    x = x + position_interpolate(self, grid_thw)
    merge = cfg.spatial_merge_size
    dim = (cfg.hidden_size // cfg.num_heads) // 2
    inv = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    inv = inv.to(x.device)
    largest = max(max(h, w) for _, h, w in grid_thw)
    table = torch.outer(torch.arange(largest, device=x.device, dtype=inv.dtype), inv)
    coords = []
    for t, h, w in grid_thw:
        rows = (
            torch.arange(h // merge, device=x.device)[:, None, None, None] * merge
            + torch.arange(merge, device=x.device)[None, None, :, None]
        )
        cols = (
            torch.arange(w // merge, device=x.device)[None, :, None, None] * merge
            + torch.arange(merge, device=x.device)[None, None, None, :]
        )
        rows = rows.expand(h // merge, w // merge, merge, merge).reshape(-1)
        cols = cols.expand(h // merge, w // merge, merge, merge).reshape(-1)
        coords.append(torch.stack((rows, cols), dim=-1).repeat(t, 1))
    freq = table[torch.cat(coords)].flatten(1)
    phase = torch.cat((freq, freq), dim=-1)
    cos, sin = phase.cos().unsqueeze(-2), phase.sin().unsqueeze(-2)
    lengths = [h * w for t, h, w in grid_thw for _ in range(t)]

    def linear(value, module):
        return F.linear(value, module.weight, module.bias)

    def norm(value, module):
        return F.layer_norm(
            value, (value.shape[-1],), module.weight, module.bias, module.eps
        )

    for block in self.blocks:
        value = norm(x, block.norm1)
        q, k, v = (
            linear(value, block.attn.qkv)
            .reshape(value.shape[0], 3, cfg.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )

        def rotate(value):
            original = value.dtype
            value = value.float()
            half = torch.cat(
                (
                    -value[..., value.shape[-1] // 2 :],
                    value[..., : value.shape[-1] // 2],
                ),
                dim=-1,
            )
            return (value * cos + half * sin).to(original)

        q, k = rotate(q), rotate(k)
        q, k, v = [value.transpose(0, 1).unsqueeze(0) for value in (q, k, v)]
        pieces = []
        for qi, ki, vi in zip(
            *(torch.split(value, lengths, dim=2) for value in (q, k, v))
        ):
            out = F.scaled_dot_product_attention(
                qi,
                ki,
                vi,
                dropout_p=0.0,
                is_causal=False,
                scale=(cfg.hidden_size // cfg.num_heads) ** -0.5,
                enable_gqa=True,
            )
            pieces.append(out.transpose(1, 2).contiguous())
        value = torch.cat(pieces, dim=1).reshape(x.shape[0], -1).contiguous()
        x = x + linear(value, block.attn.proj)
        value = norm(x, block.norm2)
        value = F.gelu(linear(value, block.mlp.linear_fc1), approximate="tanh")
        x = x + linear(value, block.mlp.linear_fc2)
    merger = self.merger
    x = norm(x, merger.norm).view(-1, merger.hidden_size)
    return linear(F.gelu(linear(x, merger.linear_fc1)), merger.linear_fc2)
