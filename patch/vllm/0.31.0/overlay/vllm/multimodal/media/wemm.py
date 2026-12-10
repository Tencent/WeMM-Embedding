# SPDX-License-Identifier: Apache-2.0
"""Model-specific media handling for WeMM; standard model defaults stay local."""

import asyncio
import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
from transformers.utils.hub import cached_file

from vllm import envs
from vllm.multimodal.media.audio import AudioMediaIO
from vllm.multimodal.processing.wemm_embedding.io import source_bytes
from vllm.multimodal.media.connector import MEDIA_CONNECTOR_REGISTRY, MediaConnector
from vllm.multimodal.media.image import ImageMediaIO
from vllm.multimodal.media.video import VideoMediaIO

ARCHITECTURE = "WeMMEmbeddingOmniModel"
MOE_ARCHITECTURE = "WeMMEmbeddingOmniMoeModel"
SMALL_ARCHITECTURE = "WeMMOmniEmbedding"


def is_wemm_model(model_config):
    architectures = getattr(model_config.hf_config, "architectures", None) or []
    return any(name in architectures for name in (ARCHITECTURE, MOE_ARCHITECTURE, SMALL_ARCHITECTURE))


def wemm_media_kwargs(model_config, overrides=None):
    from vllm.multimodal.processing.wemm_embedding.embedding_profile import EmbeddingProfile
    profile = EmbeddingProfile.from_config(model_config.hf_config)
    return {"video": {"video_backend": "wemm_embedding", "num_frames": profile.max_frames, "fps": 1.0}}


def wemm_video_uuid(uuid, video, kwargs):
    """Include paired audio, video content, and decoding options in identity."""
    metadata = video[1] if isinstance(video, tuple) and len(video) == 2 else {}
    if uuid is None and not metadata.get("audio_bytes_sha256"):
        return None  # Let the standard multimodal hasher hash decoded data.
    identity = {
        "uuid": uuid,
        "video": metadata.get("video_bytes_sha256"),
        "audio": metadata.get("audio_bytes_sha256"),
        "decode": metadata.get("wemm_decode_kwargs", kwargs),
    }
    return (
        "wemm:"
        + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    )


@MEDIA_CONNECTOR_REGISTRY.register("wemm")
class WeMMMediaConnector(MediaConnector):
    def __init__(self, *args, **kwargs):
        # Import registers the dedicated loader without replacing standard symbols.
        from vllm.multimodal import wemm_video  # noqa: F401

        super().__init__(*args, **kwargs)

    def _load_bytes(self, source, timeout):
        return source_bytes(source)

    async def _load_bytes_async(self, source, timeout):
        return await asyncio.to_thread(source_bytes, source)

    def _video_options(self, overrides):
        cap = self.media_io_kwargs.get("video", {}).get("num_frames", 64)
        frames = overrides.get('max_frames', cap)
        if type(frames) is not int or frames not in range(2, cap + 1, 2):
            raise ValueError(f'max_frames must be an even integer from 2 to {cap}')
        fixed = {"video_backend":"wemm_embedding","num_frames":frames,"fps":1.0}
        for key in ("fps", "num_frames", "nframes", "max_frames"):
            if key in overrides and overrides[key] != (1.0 if key == "fps" else frames):
                raise ValueError(f"Embedding sampling is fixed to 1 fps / {frames} frames")
        return fixed

    def fetch_image(self, image_url):
        return self._load_bytes(image_url, envs.VLLM_IMAGE_FETCH_TIMEOUT)

    async def fetch_image_async(self, image_url):
        return await self._load_bytes_async(image_url, envs.VLLM_IMAGE_FETCH_TIMEOUT)

    def _decode_video(self, data, audio_data, options):
        # All sizes use the 0.9B common-start/audio-tail timestamp policy.
        frames, metadata = data, {"wemm_original_media": True}
        metadata["video_bytes_sha256"] = hashlib.sha256(data).hexdigest()
        metadata["wemm_decode_kwargs"] = options
        if audio_data is not None:
            metadata["audio_bytes"] = audio_data
            metadata["audio_bytes_sha256"] = hashlib.sha256(audio_data).hexdigest()
        return frames, metadata

    def fetch_audio(self, audio_url):
        return self._load_bytes(audio_url, envs.VLLM_AUDIO_FETCH_TIMEOUT)

    async def fetch_audio_async(self, audio_url):
        return await self._load_bytes_async(audio_url, envs.VLLM_AUDIO_FETCH_TIMEOUT)

    def fetch_wemm_video(self, video_url, *, audio_url=None, **kwargs):
        data = self._load_bytes(video_url, envs.VLLM_VIDEO_FETCH_TIMEOUT)
        audio_data = (
            self._load_bytes(audio_url, envs.VLLM_AUDIO_FETCH_TIMEOUT)
            if audio_url
            else None
        )
        return self._decode_video(data, audio_data, self._video_options(kwargs))

    def fetch_video(self, video_url, **kwargs):
        return self.fetch_wemm_video(video_url, **kwargs)

    async def fetch_wemm_video_async(self, video_url, *, audio_url=None, **kwargs):
        data = self._load_bytes_async(video_url, envs.VLLM_VIDEO_FETCH_TIMEOUT)
        if audio_url:
            data, audio_data = await asyncio.gather(
                data,
                self._load_bytes_async(audio_url, envs.VLLM_AUDIO_FETCH_TIMEOUT),
            )
        else:
            data, audio_data = await data, None
        return await asyncio.to_thread(
            self._decode_video, data, audio_data, self._video_options(kwargs)
        )

    async def fetch_video_async(self, video_url, **kwargs):
        return await self.fetch_wemm_video_async(video_url, **kwargs)

    async def fetch_wemm_video_with_audio_url_async(
        self, video_url, audio_url, **kwargs
    ):
        return await self.fetch_wemm_video_async(
            video_url, audio_url=audio_url, **kwargs
        )
