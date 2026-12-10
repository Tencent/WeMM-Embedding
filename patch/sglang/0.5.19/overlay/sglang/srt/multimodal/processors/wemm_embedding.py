# SPDX-License-Identifier: Apache-2.0
"""SGLang native raw-media processor; accepts no prepared tensor payloads."""
import asyncio

from PIL import Image
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.models.wemm_embedding import (
    WeMMEmbeddingOmniModel,
    WeMMEmbeddingOmniMoeModel,
    WeMMOmniEmbedding,
)
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.processors.wemm_embedding_native import (
    NativeEmbeddingProcessor,
)


def token_runs(ids, token):
    positions = [i for i, value in enumerate(ids) if value == token]
    runs = []
    for index in positions:
        if runs and runs[-1][1] + 1 == index:
            runs[-1] = (runs[-1][0], index)
        else:
            runs.append((index, index))
    return runs


def single(value, allow_frames=False):
    if isinstance(value, list):
        import numpy as np

        if allow_frames and value and all(isinstance(frame, (Image.Image, np.ndarray)) for frame in value):
            return value
        if len(value) != 1:
            raise ValueError("WeMM-Embedding-Omni accepts one source item per modality")
        value = value[0]
    if isinstance(value, dict) and "wemm_inputs" in value:
        raise ValueError("Supply original media; prepared token/tensor payloads are unsupported")
    return value


class OmniEmbeddingProcessor(BaseMultimodalProcessor):
    models = [WeMMEmbeddingOmniModel, WeMMEmbeddingOmniMoeModel, WeMMOmniEmbedding]

    def __init__(self, hf_config, server_args, processor, *args, **kwargs):
        super().__init__(hf_config, server_args, processor, *args, **kwargs)
        self.native = NativeEmbeddingProcessor(server_args.model_path)

    def prepare(self, image_data, audio_data, input_text, request_obj):
        video = single(getattr(request_obj, "video_data", None), allow_frames=True)
        if video is not None:
            options = video if isinstance(video, dict) else {}
            profile = getattr(getattr(self, "native", None), "profile", None)
            cap = profile.max_frames if profile is not None else 64
            if "fps" in options and options["fps"] != 1.0:
                raise ValueError(f"Embedding sampling is fixed to 1 fps / {cap} frames")
            if getattr(request_obj, "use_audio_in_video", False):
                video = dict(options) if isinstance(video, dict) else {"url": video}
                video["use_audio"] = True
        inputs = self.native.encode(
            input_text or "",
            image=single(image_data),
            video=video,
            audio=single(audio_data),
            conversation=getattr(request_obj, "conversation", None),
            instruction=getattr(request_obj, "instruction", None),
        )
        return self._pack_prepared(inputs)

    def _pack_prepared(self, inputs):
        ids = inputs["input_ids"][0].tolist()
        config = self.hf_config
        items = []
        for modality, feature, grid, token in (
            (Modality.IMAGE, "pixel_values", "image_grid_thw", config.image_token_id),
            (Modality.VIDEO, "pixel_values_videos", "video_grid_thw", config.video_token_id),
            (Modality.AUDIO, "audio_feature", None, config.audio_token_id),
        ):
            if feature not in inputs:
                continue
            metadata = {grid: inputs[grid]} if grid else {}
            items.append(
                MultimodalDataItem(
                    modality=modality,
                    feature=inputs[feature],
                    offsets=token_runs(ids, token),
                    model_specific_data=metadata,
                )
            )
        positions = inputs["position_ids"][:, 0].cpu()
        delta = positions.max().reshape(1, 1) + 1 - len(ids)
        return MultimodalProcessorOutput(
            mm_items=items,
            input_ids=ids,
            im_token_id=config.image_token_id,
            im_start_id=config.vision_start_token_id,
            im_end_id=config.vision_end_token_id,
            video_token_id=config.video_token_id,
            audio_token_id=config.audio_token_id,
            mrope_positions=positions,
            mrope_position_delta=delta,
        )

    async def process_mm_data_async(self, image_data, input_text, request_obj, audio_data=None, **kwargs):
        return await asyncio.get_running_loop().run_in_executor(
            self.io_executor, self.prepare, image_data, audio_data, input_text, request_obj
        )
