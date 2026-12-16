# SPDX-License-Identifier: Apache-2.0
"""Native vLLM raw-media preprocessing, model execution and embedding pooling."""
import hashlib
import torch
from transformers import BatchFeature
from vllm.inputs import mm_input
from vllm.model_executor.models.adapters import as_embedding_model
from vllm.model_executor.models.utils import WeightsMapper
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems, PlaceholderRange
from vllm.multimodal.parse import MultiModalDataItems, MultiModalDataParser, ProcessorBatchItems
from vllm.multimodal.processing.wemm_embedding.processor_core import get_rope_index_qwen3_5
from .wemm_embedding_base import (
    WeMMVideoForConditionalGeneration, WeMMVideoMoeForConditionalGeneration, WeMMMultiModalProcessor,
    WeMMProcessingInfo, WeMMDummyInputsBuilder,
)


class RawMediaParser(MultiModalDataParser):
    def parse_mm_data(self, data):
        if not data:
            return MultiModalDataItems({})
        parsed = {}
        for kind, value in data.items():
            if kind not in ("image", "video", "audio"):
                raise ValueError("Expected image, video or audio media")
            if isinstance(value, dict) and "wemm_inputs" in value:
                raise ValueError("Prepared token/tensor payloads are no longer accepted; supply original media")
            # VideoItem and AudioItem tuples are one source item.
            from PIL import Image
            import numpy as np
            frame_list = kind == 'video' and isinstance(value, list) and value and all(
                isinstance(frame, (Image.Image, np.ndarray)) for frame in value)
            values = value if isinstance(value, list) and not frame_list else [value]
            if len(values) != 1:
                raise ValueError("WeMM-Embedding-Omni accepts one item per modality")
            parsed[kind] = ProcessorBatchItems(values, kind)
        return MultiModalDataItems(parsed)


class EmbeddingProcessingInfo(WeMMProcessingInfo):
    def get_data_parser(self):
        return RawMediaParser()


class EmbeddingMultiModalProcessor(WeMMMultiModalProcessor):
    def _get_media_connector(self):
        connector = getattr(self, "_media_connector", None)
        if connector is None:
            from vllm.multimodal.media.wemm import WeMMMediaConnector, wemm_media_kwargs

            model = self.info.ctx.model_config
            options = wemm_media_kwargs(model) if getattr(model, "hf_config", None) is not None else {
                "video": {"video_backend": "wemm_embedding", "num_frames": 64, "fps": 1.0}
            }
            connector = WeMMMediaConnector(
                media_io_kwargs=options,
                allowed_local_media_path=getattr(model, "allowed_local_media_path", ""),
                allowed_media_domains=getattr(model, "allowed_media_domains", None),
            )
            self._media_connector = connector
        return connector

    def apply(self, inputs, timing_ctx):
        from vllm.multimodal.processing.wemm_embedding import NativeEmbeddingProcessor

        connector = self._get_media_connector()

        def media_source(value):
            if isinstance(value, dict):
                return value.get("url", value.get("path"))
            return value

        raw = {kind: items[0] for kind, items in inputs.mm_data_items.items()}
        for kind in ("image", "audio"):
            value = raw.get(kind)
            if isinstance(value, (str, dict)):
                raw[kind] = getattr(connector, "fetch_" + kind)(media_source(value))
        video = raw.get("video")
        if isinstance(video, dict) and "frames" in video:
            pass  # Original explicit frame lists are consumed by the native processor.
        elif isinstance(video, (str, dict)):
            item_options = video if isinstance(video, dict) else {}
            connector._video_options(item_options)
            source = media_source(video)
            paired = item_options.get("audio", item_options.get("audio_url"))
            if item_options.get("use_audio"):
                paired = paired or source
            caps = {"max_frames": item_options["max_frames"]} if "max_frames" in item_options else {}
            raw["video"] = connector.fetch_wemm_video(
                source, audio_url=media_source(paired) if paired else None, **caps
            )
        elif isinstance(video, bytes):
            raw["video"] = connector._decode_video(video, None, connector._video_options({}))
        if not hasattr(self, '_native_embedding_processor'):
            self._native_embedding_processor = NativeEmbeddingProcessor(self.info.model_id)
        prepared = self._native_embedding_processor.encode(inputs.prompt, **raw,
            conversation=inputs.hf_processor_mm_kwargs.get('conversation'),
            instruction=inputs.hf_processor_mm_kwargs.get('instruction'))
        return self._pack_prepared(prepared)

    def _pack_prepared(self, prepared):
        ids = prepared["input_ids"][0].tolist()
        bundled = "audio_feature" in prepared and "video_grid_thw" in prepared
        config = self.info.get_hf_config()
        if bundled:
            # Separate video/audio items have no audio inside vision regions.
            # Preserve their two modality boundaries rather than interleave.
            bundled = self._compute_audio_groups_from_tokens(ids, self.info.get_tokenizer(),
                prepared["video_grid_thw"]) is not None
        if bundled:
            prepared["_audio_groups"] = self._compute_audio_groups_from_tokens(
                ids, self.info.get_tokenizer(), prepared["video_grid_thw"],
            )
            if prepared["_audio_groups"] is None:
                raise ValueError("Expected audio token groups inside the video frames")
            # Each request has one video. Keep a separator when several
            # requests are concatenated into the same encoder batch.
            prepared["_audio_groups"] = torch.cat([
                prepared["_audio_groups"], torch.tensor([-1], dtype=torch.long),
            ])
        elif "audio_feature" in prepared:
            # Native preprocessing returns [segments, mel_bins, frames] for one
            # audio item. Preserve its boundary when the scheduler combines
            # distinct requests into one encoder batch.
            prepared["audio_num_segments"] = torch.tensor(
                [prepared["audio_feature"].shape[0]], dtype=torch.long,
            )
        fields = self._get_mm_fields_config(BatchFeature(prepared), {})
        if bundled:
            # Shared fields retain only the first item's data in a batch.
            # Audio and its frame groups belong to each individual video.
            fields["audio_feature"] = MultiModalFieldConfig.flat_from_sizes(
                "video", torch.tensor([prepared["audio_feature"].shape[0]]),
            )
            fields["_audio_groups"] = MultiModalFieldConfig.flat_from_sizes(
                "video", torch.tensor([prepared["_audio_groups"].numel()]),
            )
        kwargs = MultiModalKwargsItems.from_hf_inputs(BatchFeature(prepared), fields)
        placeholders, hashes = {}, {}
        for modality, token in (("image", config.image_token_id),
                                 ("video", config.video_token_id),
                                 ("audio", config.audio_token_id)):
            if bundled and modality == "audio":
                continue
            mask = torch.tensor(ids) == token
            if bundled and modality == "video":
                mask |= torch.tensor(ids) == config.audio_token_id
            positions = mask.nonzero().flatten()
            if not positions.numel():
                continue
            start, end = int(positions[0]), int(positions[-1]) + 1
            placeholders[modality] = [PlaceholderRange(start, end-start, mask[start:end])]
            keys = {"image": ("pixel_values", "image_grid_thw"),
                    "video": ("pixel_values_videos", "video_grid_thw"),
                    "audio": ("audio_feature",)}[modality]
            if bundled and modality == "video":
                keys += ("audio_feature", "_audio_groups")
            values = {key: value for key, value in prepared.items() if key in keys}
            digest = hashlib.sha256()
            for key, value in sorted(values.items()):
                digest.update(key.encode())
                digest.update(str((value.shape, value.dtype)).encode())
                digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
            hashes[modality] = [digest.hexdigest()]
        return mm_input(prompt_token_ids=ids, mm_kwargs=kwargs, mm_hashes=hashes, mm_placeholders=placeholders)


class _EmbeddingMixin:
    # The embedding checkpoint nests all three towers under language_model.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={".qformer.bert.": ".qformer.",
                            "LayerNorm.beta": "LayerNorm.bias", "LayerNorm.gamma": "LayerNorm.weight"},
        orig_to_new_prefix={
            "model.language_model.audio.qformer.embeddings.position_ids": None,
            "model.language_model.audio.": "audio.",
            "model.language_model.visual.": "visual.",
            "model.audio.qformer.embeddings.position_ids": None,
            "model.audio.": "audio.",
            "model.visual.": "visual.",
            "lm_head.": "language_model.lm_head.",
            "model.language_model.": "language_model.model.",
        },
    )

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.pooler = self._init_pooler(vllm_config, prefix)
        from .wemm_embedding_vision_projection import install_vision_projections
        install_vision_projections(self, vllm_config)

    def load_weights(self, weights):
        # Bypass generic pooling prefix inference; use the explicit three-tower
        # mapper and vLLM's normal strict initialized-parameter accounting.
        def embedding_weights():
            for name, value in weights:
                if name == "logit_scale.weight" and getattr(self.config, "embedding_logit_scale", False):
                    if value.shape not in ((), (1,)) or not bool(torch.isfinite(value).all()):
                        raise ValueError("Invalid trained embedding logit scale")
                    # Contrastive training scales pairwise logits, not the
                    # normalized embedding returned by the pooling API.
                    self._wemm_embedding_logit_scale = value.item()
                    continue
                yield name, value
        return self._embedding_backbone.load_weights(self, embedding_weights())

    def _init_pooler(self, vllm_config, prefix=""):
        from vllm.model_executor.layers.pooler.seqwise.poolers import SequencePooler
        from vllm.model_executor.layers.pooler.seqwise.methods import LastPool
        from vllm.model_executor.layers.pooler.seqwise.heads import EmbeddingPoolerHead
        from vllm.multimodal.processing.wemm_embedding.embedding_profile import EmbeddingProfile
        profile = EmbeddingProfile.from_config(vllm_config.model_config.hf_config) if vllm_config is not None else None
        from .wemm_embedding_pooling import pool_embedding
        class OmniEmbeddingHead(EmbeddingPoolerHead):
            def forward(self, pooled_data, pooling_metadata):
                if isinstance(pooled_data, list):
                    pooled_data = torch.stack(pooled_data)
                vectors = []
                for hidden, params in zip(pooled_data, pooling_metadata.pooling_params):
                    if profile is not None and params.dimensions is not None and params.dimensions not in profile.mrl_dimensions:
                        raise ValueError(f'Supported MRL dimensions: {profile.mrl_dimensions}')
                    value = pool_embedding(hidden, params.dimensions,
                        output_dimension=profile.output_dimension if profile else None,
                        normalize=params.use_activation,
                        normalization=profile.pooling_normalization if profile else 'bf16_full_then_fp32_mrl')
                    vectors.append(value)
                return torch.stack(vectors) if len({v.shape for v in vectors})==1 else vectors
        return SequencePooler(LastPool(), OmniEmbeddingHead())

    def get_mrope_input_positions(self, input_tokens, mm_features):
        grids = {}
        for modality in ("image", "video"):
            key = modality + "_grid_thw"
            values = [feature.data[key].data.reshape(-1, 3).cpu()
                      for feature in mm_features if feature.modality == modality]
            grids[key] = torch.cat(values) if values else None
        positions, delta = get_rope_index_qwen3_5(
            self.config.vision_config.spatial_merge_size,
            input_ids=torch.tensor([input_tokens]), **grids,
        )
        return positions[:, 0], int(delta.item())


@MULTIMODAL_REGISTRY.register_processor(
    EmbeddingMultiModalProcessor, info=EmbeddingProcessingInfo,
    dummy_inputs=WeMMDummyInputsBuilder,
)
class WeMMEmbeddingOmniModel(_EmbeddingMixin, as_embedding_model(WeMMVideoForConditionalGeneration)):
    _embedding_backbone = WeMMVideoForConditionalGeneration


@MULTIMODAL_REGISTRY.register_processor(
    EmbeddingMultiModalProcessor, info=EmbeddingProcessingInfo,
    dummy_inputs=WeMMDummyInputsBuilder,
)
class WeMMOmniEmbedding(_EmbeddingMixin, as_embedding_model(WeMMVideoForConditionalGeneration)):
    """Checkpoint architecture alias using the common Dense implementation."""
    _embedding_backbone = WeMMVideoForConditionalGeneration



@MULTIMODAL_REGISTRY.register_processor(
    EmbeddingMultiModalProcessor, info=EmbeddingProcessingInfo,
    dummy_inputs=WeMMDummyInputsBuilder,
)
class WeMMEmbeddingOmniMoeModel(_EmbeddingMixin, as_embedding_model(WeMMVideoMoeForConditionalGeneration)):
    _embedding_backbone = WeMMVideoMoeForConditionalGeneration

    def __init__(self, *, vllm_config, prefix=""):
        if vllm_config.quant_config is not None:
            raise ValueError("Use the released BF16 checkpoint")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if getattr(vllm_config.model_config.hf_config, "wemm_sealed_moe", False):
            from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
            from .wemm_embedding_moe_vision import install_vision

            tp = get_tensor_model_parallel_world_size()
            cfg = vllm_config
            if (cfg.model_config.dtype != torch.bfloat16 or cfg.parallel_config.enable_expert_parallel
                    or cfg.parallel_config.pipeline_parallel_size != 1 or self.visual.tp_size != tp):
                raise ValueError("Omni MoE requires BF16, ordinary tensor parallelism and sharded vision")
            if (cfg.scheduler_config.enable_chunked_prefill or cfg.cache_config.enable_prefix_caching
                    or not cfg.model_config.enforce_eager):
                raise ValueError("Omni MoE requires full prefill, no prefix cache and eager execution")
            install_vision(self.visual, self.config.vision_config, tp, get_tp_group().all_gather)
