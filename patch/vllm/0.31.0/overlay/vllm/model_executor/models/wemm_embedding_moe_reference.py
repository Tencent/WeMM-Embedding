"""HF-aligned arithmetic on native vLLM parameters, regular TP=1 or TP=2.

Gather one layer's shards before matmul to avoid BF16 partial-reduction rounding.
The aligned route trades communication and duplicate compute for reproducibility.
"""

import types
import torch
from .wemm_embedding_moe_numerics import (
    reference_gdn,
    reference_moe,
    reference_norm,
    reference_attention,
    reference_vision,
)
from .wemm_embedding_moe_views import Views


def configure_precision(config):
    if config.vision_config.hidden_act != "gelu_pytorch_tanh":
        raise ValueError("HF-aligned vision requires gelu_pytorch_tanh")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def gather(value, dim):
    from vllm.distributed import get_tp_group

    return get_tp_group().all_gather(value, dim=dim)


def gdn_forward(self, hidden_states):
    output = torch.empty_like(hidden_states)
    reference_gdn(self._embedding_views.gdn(self), hidden_states, output)
    return output


def moe_forward(self, hidden_states):
    return reference_moe(self._embedding_views.moe(self), hidden_states)


def attention_forward(self, positions, hidden_states):
    output = torch.empty_like(hidden_states)
    reference_attention(
        self._embedding_views.attention(self), positions, output, hidden_states
    )
    return output


def vision_forward(self, x, grid_thw):
    return reference_vision(self._embedding_views.vision(self), x, grid_thw)


def _validate_prefill_execution(cfg):
    if (
        cfg.scheduler_config.max_num_seqs != 1
        or cfg.scheduler_config.enable_chunked_prefill
        or cfg.cache_config.enable_prefix_caching
        or not cfg.model_config.enforce_eager
    ):
        raise ValueError(
            "MoE embeddings require full prefill, no prefix cache and eager execution; "
            "the BF16 reference implementation additionally requires one sequence"
        )


def install(model, vllm_config):
    from vllm.distributed import get_tensor_model_parallel_world_size

    configure_precision(model.config)
    tp = get_tensor_model_parallel_world_size()
    cfg = vllm_config
    if (
        cfg.model_config.dtype != torch.bfloat16
        or cfg.parallel_config.enable_expert_parallel
    ):
        raise ValueError(
            "HF-aligned MoE embeddings require BF16 regular tensor parallelism"
        )
    if cfg.parallel_config.pipeline_parallel_size != 1 or model.visual.tp_size != tp:
        raise ValueError(
            "HF-aligned MoE embeddings require PP=1 and weight-parallel vision"
        )
    _validate_prefill_execution(cfg)
    views = Views(model.config, tp, gather)
    norms = [model.language_model.model.norm]
    for layer in model.language_model.model.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn._embedding_views = views
            layer.linear_attn.forward = types.MethodType(gdn_forward, layer.linear_attn)
        else:
            layer.self_attn._embedding_views = views
            layer.self_attn.forward = types.MethodType(
                attention_forward, layer.self_attn
            )
        layer.mlp._embedding_views = views
        layer.mlp.forward = types.MethodType(moe_forward, layer.mlp)
        norms.extend([layer.input_layernorm, layer.post_attention_layernorm])
    for norm in norms:
        norm._forward_method = types.MethodType(reference_norm, norm)
    model.visual._embedding_views = views
    model.visual.forward = types.MethodType(vision_forward, model.visual)
