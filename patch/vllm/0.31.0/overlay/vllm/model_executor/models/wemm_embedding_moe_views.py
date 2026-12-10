"""Temporary complete-weight views for HF-aligned tensor-parallel embeddings.

Views live for one layer call, retain native checkpoint parameters and avoid
rounding each rank's partial BF16 result before the reduction.
"""

from types import SimpleNamespace as NS


class Lookup:
    def __init__(self, weight):
        self.weight = weight

    def __call__(self, indices):
        import torch.nn.functional as F

        return F.embedding(indices, self.weight)


class Views:
    def __init__(self, config, tp_size, gather):
        assert tp_size in (1, 2)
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
        import torch

        expected = sum(sizes) // self.tp_size
        assert value.shape[dim] == expected, (value.shape, dim, sizes, self.tp_size)
        if self.tp_size == 1:
            return value.contiguous()
        assert all(n % self.tp_size == 0 for n in sizes)
        local = value.split([n // self.tp_size for n in sizes], dim=dim)
        return torch.cat([self.joined(part, dim) for part in local], dim=dim)

    @staticmethod
    def linear(weight, bias=None):
        import torch.nn.functional as F

        return lambda x: (F.linear(x, weight, bias), None)

    def gdn(self, module):
        cfg = self.config.text_config
        key = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        value = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        heads = cfg.linear_num_value_heads
        qkvz = self.stacked(module.in_proj_qkvz.weight, [key, key, value, value], 0)
        ba = self.stacked(module.in_proj_ba.weight, [heads, heads], 0)
        conv = self.stacked(module.conv1d.weight, [key, key, value], 0)
        out = self.joined(module.out_proj.weight, 1)
        return NS(
            tp_size=1,
            key_dim=key,
            gdn_implementation=getattr(self.config, "embedding_inference", {}).get("gdn_implementation"),
            gdn_activation=cfg.hidden_act,
            value_dim=value,
            num_v_heads=heads,
            num_k_heads=cfg.linear_num_key_heads,
            head_k_dim=cfg.linear_key_head_dim,
            head_v_dim=cfg.linear_value_head_dim,
            conv_kernel_size=cfg.linear_conv_kernel_dim,
            conv1d=NS(weight=conv, bias=None),
            dt_bias=self.joined(module.dt_bias, 0),
            A_log=self.joined(module.A_log, 0),
            norm=module.norm,
            layer_norm_epsilon=cfg.rms_norm_eps,
            in_proj_qkvz=NS(weight=qkvz),
            in_proj_ba=NS(weight=ba),
            out_proj=self.linear(out),
        )

    def moe(self, module):
        import torch

        cfg = self.config.text_config
        intermediate = cfg.moe_intermediate_size
        experts = module.experts.routed_experts
        assert experts.w13_weight.shape[0] == cfg.num_experts, "Only tensor parallel experts are supported"
        w13 = self.stacked(experts.w13_weight, [intermediate, intermediate], 1)
        w2 = self.joined(experts.w2_weight, 2)
        shared = module.shared_expert
        assert shared is not None, "Expected a separate shared expert"
        shared_size = cfg.shared_expert_intermediate_size
        if shared.gate_up_proj.weight.shape[0] == 2 * shared_size:
            shared13 = shared.gate_up_proj.weight
            shared2 = shared.down_proj.weight
        else:
            shared13 = self.stacked(
                shared.gate_up_proj.weight, [shared_size, shared_size], 0
            )
            shared2 = self.joined(shared.down_proj.weight, 1)
        return NS(
            tp_size=1,
            ep_size=1,
            n_routed_experts=cfg.num_experts,
            hf511_router=getattr(self.config, "wemm_sealed_moe", False),
            gate=module.gate,
            experts=NS(top_k=cfg.num_experts_per_tok, w13_weight=w13, w2_weight=w2),
            shared_expert=NS(
                gate_up_proj=NS(weight=shared13), down_proj=NS(weight=shared2)
            ),
            shared_expert_gate=module.shared_expert_gate,
        )

    def attention(self, module):
        cfg = self.config.text_config
        q = cfg.num_attention_heads * cfg.head_dim
        kv = cfg.num_key_value_heads * cfg.head_dim
        qkv = self.stacked(module.qkv_proj.weight, [q * 2, kv, kv], 0)
        out = self.joined(module.o_proj.weight, 1)
        return NS(
            num_heads=cfg.num_attention_heads,
            total_num_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            q_size=q,
            kv_size=kv,
            qkv_proj=NS(weight=qkv),
            q_norm=module.q_norm,
            k_norm=module.k_norm,
            o_proj=self.linear(out),
            scaling=cfg.head_dim**-0.5,
            rope_parameters=cfg.rope_parameters,
        )

    def vision(self, module):
        import torch

        cfg = self.config.vision_config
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
