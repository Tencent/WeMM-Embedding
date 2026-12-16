# SPDX-License-Identifier: Apache-2.0
"""Native SGLang Qwen3.5 + Whisper/Q-Former, LAST token embeddings."""
import torch
from torch import nn
from sglang.srt.layers.pooler import EmbeddingPoolerOutput, pool_hidden_states, PoolingType
from .wemm_embedding_base import WeMMVideoForConditionalGeneration, WeMMVideoMoeForConditionalGeneration


class OmniPooler(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = profile

    def forward(self, hidden_states, forward_batch):
        from .wemm_embedding_pooling import pool_embedding
        pooled = pool_hidden_states(PoolingType.LAST, hidden_states, forward_batch)
        result = []
        for item, dim in zip(pooled, forward_batch.dimensions or [None] * len(pooled)):
            if self.profile is not None and dim is not None and dim not in self.profile.mrl_dimensions:
                raise ValueError(f'Supported MRL dimensions: {self.profile.mrl_dimensions}')
            result.append(pool_embedding(item, dim,
                output_dimension=self.profile.output_dimension if self.profile else None,
                normalization=self.profile.pooling_normalization if self.profile else 'bf16_full_then_fp32_mrl'))
        vector = torch.stack(result) if len({item.shape for item in result}) == 1 else result
        return EmbeddingPoolerOutput(embeddings=vector)


class _EmbeddingMixin:
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config, quant_config, prefix)
        from sglang.srt.multimodal.processors.wemm_embedding_native.embedding_profile import EmbeddingProfile
        self.pooler = OmniPooler(EmbeddingProfile.from_config(config))
        from .wemm_embedding_vision_projection import install_vision_projections
        install_vision_projections(self, config, quant_config)

    def load_weights(self, weights):
        def normalized():
            for name, value in weights:
                if name == "logit_scale.weight" and getattr(self.config, "embedding_logit_scale", False):
                    if value.shape not in ((), (1,)) or not bool(torch.isfinite(value).all()):
                        raise ValueError("Invalid trained embedding logit scale")
                    self._wemm_embedding_logit_scale = value.item()
                    continue
                for tower in ("audio", "visual"):
                    prefix = "model.language_model." + tower + "."
                    if name.startswith(prefix):
                        name = "model." + tower + "." + name[len(prefix):]
                        break
                yield name, value
        return super().load_weights(normalized())


class WeMMEmbeddingOmniModel(_EmbeddingMixin, WeMMVideoForConditionalGeneration):
    pass


class WeMMOmniEmbedding(_EmbeddingMixin, WeMMVideoForConditionalGeneration):
    """Checkpoint architecture alias using the common Dense implementation."""


class WeMMEmbeddingOmniMoeModel(_EmbeddingMixin, WeMMVideoMoeForConditionalGeneration):
    def __init__(self, config, quant_config=None, prefix=""):
        if quant_config is not None:
            raise ValueError("Use the released BF16 checkpoint")
        super().__init__(config, quant_config, prefix)
        if getattr(config, "wemm_sealed_moe", False):
            from sglang.srt.distributed.parallel_state import get_tp_group
            from sglang.srt.runtime_context import get_parallel
            from sglang.srt.server_args import get_global_server_args
            from .wemm_embedding_moe_vision import install_vision

            cfg = get_global_server_args()
            parallel = get_parallel()
            if (parallel.attn_tp_size != parallel.tp_size or cfg.pp_size != 1 or cfg.ep_size != 1
                    or cfg.dtype != "bfloat16" or self.visual.use_data_parallel):
                raise ValueError("Omni MoE requires BF16, ordinary tensor parallelism and sharded vision")
            if cfg.chunked_prefill_size > 0 or not cfg.disable_radix_cache or not cfg.disable_cuda_graph:
                raise ValueError("Omni MoE requires full prefill, no radix cache and eager execution")
            install_vision(self.visual, config.vision_config, parallel.tp_size, get_tp_group().all_gather)


EntryClass = [WeMMEmbeddingOmniModel, WeMMEmbeddingOmniMoeModel, WeMMOmniEmbedding]
