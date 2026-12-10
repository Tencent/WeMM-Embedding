# Copyright 2026 The Qwen Team and the HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# http://www.apache.org/licenses/LICENSE-2.0
"""BF16 embedding arithmetic aligned with Transformers 5.11.0 Qwen3.5 MoE.

The native backend owns parameter loading, media preparation and scheduling.
These operators process one complete sequence without persistent KV/GDN state.
Keep operation order: changing a BF16 intermediate changes MoE routing later.
"""
import torch
import torch.nn.functional as F


def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
    """This function is intended to align with the l2norm implementation in the FLA library."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32)
        for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device),
        diagonal=0,
    )

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device),
        diagonal=1,
    )

    # for each chunk
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(
                -1, -2
            )
            @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(
        core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
    )
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def reference_gdn(self, hidden_states, output):
    import torch
    import torch.nn.functional as F

    n = hidden_states.shape[0]
    qkv_size = 2 * self.key_dim + self.value_dim
    mixed = F.linear(hidden_states, self.in_proj_qkvz.weight[:qkv_size])
    z = F.linear(hidden_states, self.in_proj_qkvz.weight[qkv_size:])
    b = F.linear(hidden_states, self.in_proj_ba.weight[: self.num_v_heads])
    a = F.linear(hidden_states, self.in_proj_ba.weight[self.num_v_heads :])
    mixed = mixed.T.unsqueeze(0)
    policy = getattr(self, "gdn_implementation", None)
    if policy == "fused":
        from causal_conv1d import causal_conv1d_fn
        from fla.modules.fused_norm_gate import rms_norm_gated
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        mixed = causal_conv1d_fn(
            mixed, self.conv1d.weight.squeeze(1), self.conv1d.bias, activation=self.gdn_activation
        )
        gdn = chunk_gated_delta_rule
    else:
        mixed = F.silu(F.conv1d(
            mixed,
            self.conv1d.weight,
            bias=self.conv1d.bias,
            padding=self.conv_kernel_size - 1,
            groups=qkv_size,
        )[:, :, :n])
        gdn = torch_chunk_gated_delta_rule
        if policy == "torch":
            from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
                torch_chunk_gated_delta_rule as gdn,
            )
    mixed = mixed.transpose(1, 2)
    q, k, v = mixed.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
    q = q.reshape(1, n, -1, self.head_k_dim)
    k = k.reshape(1, n, -1, self.head_k_dim)
    v = v.reshape(1, n, -1, self.head_v_dim)
    ratio = self.num_v_heads // self.num_k_heads
    q = q.repeat_interleave(ratio, dim=2)
    k = k.repeat_interleave(ratio, dim=2)
    beta = b.sigmoid().unsqueeze(0)
    g = (-self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)).unsqueeze(0)
    core, _ = gdn(
        q, k, v, g, beta, use_qk_l2norm_in_kernel=True
    )
    core = core.reshape(-1, self.head_v_dim)
    z = z.reshape(-1, self.head_v_dim)
    if policy == "fused":
        normalized = rms_norm_gated(
            core, z, self.norm.weight, None, self.gdn_activation, eps=self.layer_norm_epsilon
        )
    else:
        dtype = core.dtype
        normalized = core.float() * torch.rsqrt(
            core.float().pow(2).mean(-1, keepdim=True) + self.layer_norm_epsilon
        )
        normalized = self.norm.weight * normalized.to(dtype)
        normalized = (normalized * F.silu(z.float())).to(dtype)
    output[:n], _ = self.out_proj(normalized.reshape(n, -1))


def reference_moe(self, hidden_states):
    import torch
    import torch.nn.functional as F

    assert self.tp_size == 1 and self.ep_size == 1
    logits = F.linear(hidden_states, self.gate.weight)
    probs = F.softmax(logits, dim=-1, dtype=torch.float32)
    weights, indices = probs.topk(self.experts.top_k, dim=-1)
    weights = weights / weights.sum(-1, keepdim=True)
    if getattr(self, "hf511_router", False):
        weights = weights.to(logits.dtype)
    count = hidden_states.shape[0]
    topk = indices.shape[-1]
    token = (
        torch.arange(count, device=hidden_states.device)
        .unsqueeze(1)
        .expand(-1, topk)
        .reshape(-1)
    )
    expert_ids = indices.reshape(-1)
    perm = torch.argsort(expert_ids)
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(perm.numel(), device=perm.device)
    selected = hidden_states[token[perm]]
    offsets = torch.histc(
        expert_ids[perm].int(),
        bins=self.n_routed_experts,
        min=0,
        max=self.n_routed_experts - 1,
    ).cumsum(0, dtype=torch.int32)
    grouped = getattr(F, "grouped_mm", None) or torch._grouped_mm
    projected = grouped(
        selected, self.experts.w13_weight.transpose(-2, -1), offs=offsets
    )
    gate, up = projected.chunk(2, -1)
    value = grouped(
        F.silu(gate) * up, self.experts.w2_weight.transpose(-2, -1), offs=offsets
    )
    weighted = value * weights.reshape(-1)[perm, None]
    result = weighted[inverse].reshape(count, topk, -1).sum(1).to(hidden_states.dtype)
    shared = self.shared_expert
    if shared is not None:
        gate_weight, up_weight = shared.gate_up_proj.weight.chunk(2, dim=0)
        gate = F.linear(hidden_states, gate_weight)
        up = F.linear(hidden_states, up_weight)
        value = F.linear(F.silu(gate) * up, shared.down_proj.weight)
        value = (
            F.sigmoid(F.linear(hidden_states, self.shared_expert_gate.weight)) * value
        )
        result = result + value
    return result


def reference_norm(self, x, residual=None):
    import torch

    if residual is not None:
        x = x + residual
        residual = x
    value = x.float() * torch.rsqrt(
        x.float().pow(2).mean(-1, keepdim=True) + self.variance_epsilon
    )
    value = (value * (1.0 + self.weight.float())).to(x.dtype)
    return value if residual is None else (value, residual)


def reference_attention(self, positions, output, hidden_states):
    import torch
    import torch.nn.functional as F

    n = hidden_states.shape[0]
    qw, kw, vw = self.qkv_proj.weight.split(
        [self.q_size * 2, self.kv_size, self.kv_size], dim=0
    )
    qgate = F.linear(hidden_states, qw).reshape(1, n, self.num_heads, self.head_dim * 2)
    q, gate = qgate.chunk(2, dim=-1)
    k = F.linear(hidden_states, kw).reshape(1, n, self.num_kv_heads, self.head_dim)
    v = (
        F.linear(hidden_states, vw)
        .reshape(1, n, self.num_kv_heads, self.head_dim)
        .transpose(1, 2)
    )

    def norm(x, module):
        value = x.float() * torch.rsqrt(
            x.float().pow(2).mean(-1, keepdim=True) + module.variance_epsilon
        )
        return (value * (1.0 + module.weight.float())).to(x.dtype)

    q = norm(q, self.q_norm).transpose(1, 2)
    k = norm(k, self.k_norm).transpose(1, 2)
    rope = self.rope_parameters
    dim = int(self.head_dim * rope.get("partial_rotary_factor", 0.25))
    inv = 1.0 / (
        rope["rope_theta"]
        ** (torch.arange(0, dim, 2, dtype=torch.int64, device=q.device).float() / dim)
    )
    if positions.ndim == 1:
        positions = positions.unsqueeze(0).expand(3, -1)
    freqs = (
        inv[None, None, :, None].expand(3, 1, -1, 1)
        @ positions[:, None, None, :].float()
    ).transpose(2, 3)
    ft = freqs[0]
    for axis, offset in enumerate((1, 2), start=1):
        sl = slice(offset, rope.get("mrope_section", [11, 11, 10])[axis] * 3, 3)
        ft[..., sl] = freqs[axis, ..., sl]
    phase = torch.cat((ft, ft), dim=-1)
    cos = phase.cos().to(q.dtype).unsqueeze(1)
    sin = phase.sin().to(q.dtype).unsqueeze(1)

    def rotate(x):
        rot, tail = x[..., :dim], x[..., dim:]
        half = torch.cat((-rot[..., dim // 2 :], rot[..., : dim // 2]), dim=-1)
        return torch.cat((rot * cos + half * sin, tail), dim=-1)

    q, k = rotate(q), rotate(k)
    attn = F.scaled_dot_product_attention(
        q, k, v, dropout_p=0.0, is_causal=n > 1, scale=self.scaling, enable_gqa=True
    )
    attn = attn.transpose(1, 2).contiguous().reshape(1, n, -1)
    attn = attn * torch.sigmoid(gate.reshape(1, n, -1))
    output[:], _ = self.o_proj(attn.reshape(n, -1))


def position_interpolate(self, grid_thw):
    grid_thw_list = grid_thw.tolist()
    grid_ts = [row[0] for row in grid_thw_list]
    grid_hs = [row[1] for row in grid_thw_list]
    grid_ws = [row[2] for row in grid_thw_list]
    device = self.pos_embed.weight.device

    idx_list = [[] for _ in range(4)]
    weight_list = [[] for _ in range(4)]

    for t, h, w in grid_thw_list:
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

    patch_pos_embeds = patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws)])

    patch_pos_embeds_permute = []
    merge_size = self.config.spatial_merge_size
    for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws):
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


def reference_vision(self, x, grid_thw):
    import torch
    import torch.nn.functional as F

    if isinstance(grid_thw, list):
        grid_thw = torch.tensor(grid_thw, device=x.device, dtype=torch.int64)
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
    largest = max(max(h, w) for t, h, w in grid_thw.tolist())
    table = torch.outer(torch.arange(largest, device=x.device, dtype=inv.dtype), inv)
    coords = []
    for t, h, w in grid_thw.tolist():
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
    lengths = torch.repeat_interleave(
        grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
    ).tolist()

    def linear(value, module):
        return F.linear(value, module.weight, module.bias)

    def norm(value, module):
        return F.layer_norm(
            value, (value.shape[-1],), module.weight, module.bias, module.eps
        )

    for block in self.blocks:
        value = norm(x, block.norm1)
        qkv = getattr(block.attn, "qkv", None)
        if qkv is None:
            qkv = block.attn.qkv_proj
        q, k, v = (
            linear(value, qkv)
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
