from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch


def _load_whisper_feature_extractor_cls():
    try:
        from transformers import WhisperFeatureExtractor

        return WhisperFeatureExtractor
    except ImportError:
        try:
            from transformers.models.whisper.feature_extraction_whisper import WhisperFeatureExtractor

            return WhisperFeatureExtractor
        except Exception as exc:
            raise ImportError(
                "`WhisperFeatureExtractor` is unavailable in the current `transformers` environment. "
                "Please install a transformers version with Whisper support."
            ) from exc


class WhisperFeatureExtract(object):
    def __init__(
        self,
        input_key="audio_data",
        output_spectrogram_key="audio_feature",
        output_spectrogram_length_key="audio_lengths",
        sampling_rate=16000,
        chunk_length=30,
        whisper_configs=None,
        max_audio_seconds=None,
        second_per_window=0.5,
        **kwargs,
    ):
        del kwargs
        whisper_configs = dict(whisper_configs or {})
        whisper_configs.setdefault("sampling_rate", int(sampling_rate))
        whisper_configs.setdefault("chunk_length", int(chunk_length))
        whisper_configs.setdefault("feature_size", whisper_configs.get("num_mel_bins", 80))
        whisper_configs.setdefault("hop_length", 160)

        whisper_feature_extractor_cls = _load_whisper_feature_extractor_cls()
        self.audio_processor = whisper_feature_extractor_cls(**whisper_configs)
        self.input_key = input_key
        self.output_spectrogram_key = output_spectrogram_key
        self.output_spectrogram_length_key = output_spectrogram_length_key
        self.sampling_rate = int(sampling_rate)
        self.chunk_length = int(chunk_length)
        self.max_audio_seconds = max_audio_seconds
        self.second_per_window = float(second_per_window)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        whisper_configs = dict(kwargs.pop("whisper_configs", {}) or {})
        instance = cls(whisper_configs=whisper_configs, **kwargs)
        whisper_feature_extractor_cls = _load_whisper_feature_extractor_cls()
        instance.audio_processor = whisper_feature_extractor_cls.from_pretrained(
            pretrained_model_name_or_path,
            **whisper_configs,
        )
        return instance

    def __call__(self, results: dict) -> dict:
        audio_feature, audio_lengths = self.extract_audio_features(results[self.input_key])
        results[self.output_spectrogram_key] = audio_feature
        results[self.output_spectrogram_length_key] = audio_lengths
        return results

    def extract_audio_features(self, audio_sources):
        if not isinstance(audio_sources, Sequence) or isinstance(audio_sources, (str, bytes, bytearray)):
            raise TypeError("`audio_sources` must be a sequence of raw audio arrays or mappings.")

        normalized_audio = [self._normalize_audio_source(source) for source in audio_sources]
        if self.max_audio_seconds is not None and normalized_audio:
            max_length = max(audio.shape[0] for audio in normalized_audio)
            assert self.max_audio_seconds * self.sampling_rate >= max_length, (
                f"audio seconds {self.max_audio_seconds}: {max_length / self.sampling_rate}"
            )

        audio_inputs = []
        audio_lengths = []
        for audio in normalized_audio:
            spectrogram_chunks = self._build_spectrogram_chunks(audio)
            audio_inputs.append(torch.stack(spectrogram_chunks, dim=0))
            audio_lengths.append(self._compute_audio_length(audio.shape[0]))

        if not audio_inputs:
            feature_size = int(getattr(self.audio_processor, "feature_size", 80) or 80)
            return torch.empty((0, feature_size, 0), dtype=torch.float32), []

        return torch.cat(audio_inputs, dim=0), audio_lengths

    def _build_spectrogram_chunks(self, audio: np.ndarray) -> list[torch.Tensor]:
        chunk_num_samples = int(self.chunk_length * self.sampling_rate)
        if chunk_num_samples <= 0:
            raise ValueError(f"Invalid chunk size: {chunk_num_samples}")

        if audio.shape[0] < self.sampling_rate:
            padding = self.sampling_rate - audio.shape[0]
            audio = np.pad(audio, (0, padding), mode="constant", constant_values=0)

        audio_chunks = [
            audio[offset : offset + chunk_num_samples]
            for offset in range(0, audio.shape[0], chunk_num_samples)
        ]
        if not audio_chunks:
            audio_chunks = [np.zeros((self.sampling_rate,), dtype=np.float32)]

        return [
            self.audio_processor(chunk, sampling_rate=self.sampling_rate, return_tensors="pt")["input_features"].squeeze(0)
            for chunk in audio_chunks
        ]

    def _compute_audio_length(self, num_samples: int) -> int:
        chunk_num_samples = int(self.chunk_length * self.sampling_rate)
        windows_per_chunk = round(1 / self.second_per_window)
        return int(math.ceil(num_samples / chunk_num_samples) * self.chunk_length * windows_per_chunk)

    def _normalize_audio_source(self, audio_source: Any) -> np.ndarray:
        sampling_rate = self.sampling_rate
        data = audio_source

        if isinstance(audio_source, Mapping):
            sampling_rate = int(audio_source.get("sampling_rate", self.sampling_rate))
            data = None
            for key in ("audio", "array", "samples", "data"):
                if key in audio_source:
                    data = audio_source[key]
                    break
            if data is None:
                raise ValueError("Audio mapping must contain one of: `audio`, `array`, `samples`, `data`.")
            if isinstance(data, Mapping):
                nested = dict(data)
                nested.setdefault("sampling_rate", sampling_rate)
                return self._normalize_audio_source(nested)

        array = self._to_mono_float_array(data)
        if sampling_rate != self.sampling_rate:
            array = self._resample_audio(array, sampling_rate, self.sampling_rate)
        return array.astype(np.float32, copy=False)

    @staticmethod
    def _to_mono_float_array(data: Any) -> np.ndarray:
        if isinstance(data, torch.Tensor):
            array = data.detach().cpu().numpy()
        else:
            array = np.asarray(data, dtype=np.float32)

        array = array.astype(np.float32, copy=False)
        if array.ndim == 0:
            array = array.reshape(1)
        elif array.ndim > 1:
            array = np.squeeze(array)
            if array.ndim > 1:
                channel_axis = int(np.argmin(array.shape))
                array = array.mean(axis=channel_axis)
        array = np.asarray(array, dtype=np.float32).reshape(-1)
        if array.size == 0:
            array = np.zeros((1,), dtype=np.float32)
        return array

    @staticmethod
    def _resample_audio(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
        if src_rate == dst_rate:
            return audio.astype(np.float32, copy=False)
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError(f"Invalid sampling rate conversion: {src_rate} -> {dst_rate}")
        if audio.size == 0:
            return np.zeros((1,), dtype=np.float32)

        src_positions = np.arange(audio.shape[0], dtype=np.float32)
        target_length = max(1, int(round(audio.shape[0] * float(dst_rate) / float(src_rate))))
        dst_positions = np.linspace(0, max(audio.shape[0] - 1, 0), num=target_length, dtype=np.float32)
        return np.interp(dst_positions, src_positions, audio).astype(np.float32, copy=False)
