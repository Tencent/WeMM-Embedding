"""HF-aligned arithmetic on native SGLang parameters, regular TP=1 or TP=2.

Each layer gathers its shards before matmul. The single-sequence embedding path
does not use persistent KV/GDN state or the fused distributed MLP communicator.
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
    from sglang.srt.distributed.parallel_state import get_tp_group

    return get_tp_group().all_gather(value, dim=dim)


def layer_forward(
    self, positions, hidden_states, residual=None, forward_batch=None, **kwargs
):
    if forward_batch is not None:
        if forward_batch.forward_mode.is_idle():
            return hidden_states, residual
        if (
            not forward_batch.forward_mode.is_extend()
            or forward_batch.batch_size != 1
            or any(forward_batch.extend_prefix_lens_cpu)
        ):
            raise ValueError(
                "HF-aligned MoE embeddings require one complete sequence with no prefix"
            )
    if residual is not None:
        hidden_states = hidden_states + residual
    residual = hidden_states
    value = reference_norm(self.input_layernorm, hidden_states)
    attention = torch.empty_like(value)
    if hasattr(self, "linear_attn"):
        reference_gdn(self._embedding_views.gdn(self.linear_attn), value, attention)
    else:
        reference_attention(
            self._embedding_views.attention(self), positions, attention, value
        )
    residual = residual + attention
    value = reference_norm(self.post_attention_layernorm, residual)
    return reference_moe(self._embedding_views.moe(self.mlp), value), residual


def vision_forward(self, x, grid_thw):
    return reference_vision(self._embedding_views.vision(self), x, grid_thw)


def _validate_prefill_execution(cfg):
    if (
        cfg.max_running_requests != 1
        or cfg.chunked_prefill_size > 0
        or not cfg.disable_radix_cache
        or not cfg.disable_cuda_graph
    ):
        raise ValueError(
            "MoE embeddings require full prefill, no radix cache and eager execution; "
            "the BF16 reference implementation additionally requires one sequence"
        )


def install(model, config):
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.server_args import get_global_server_args

    configure_precision(config)
    cfg = get_global_server_args()
    parallel = get_parallel()
    tp = parallel.tp_size
    if parallel.attn_tp_size != tp or cfg.pp_size != 1 or cfg.ep_size != 1:
        raise ValueError(
            "HF-aligned MoE embeddings require regular tensor parallelism and PP=EP=1"
        )
    if (
        cfg.dtype != "bfloat16"
        or model.visual.use_data_parallel
    ):
        raise ValueError(
            "HF-aligned MoE embeddings require BF16, one full prefill, eager execution and weight-parallel vision"
        )
    _validate_prefill_execution(cfg)
    views = Views(config, tp, gather)
    for layer in model.model.layers:
        if layer.mlp.tp_size != tp or layer.mlp.enable_shared_expert_fusion:
            raise ValueError(
                "HF-aligned MoE embeddings require separate tensor-parallel shared experts"
            )
        layer._embedding_views = views
        layer.forward = types.MethodType(layer_forward, layer)
    model.model.norm.forward = types.MethodType(reference_norm, model.model.norm)
    model.visual._embedding_views = views
    model.visual.forward = types.MethodType(vision_forward, model.visual)
