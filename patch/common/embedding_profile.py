"""Resolve model configuration without shadowing the standard profile module."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class EmbeddingProfile:
    exported_embeddings: bool
    mel_bins: int
    second_per_window: float
    max_frames: int
    max_tokens: int
    max_audio_seconds: int
    max_text_length: object
    hidden_size: int
    output_dimension: int
    mrl_dimensions: tuple
    pooling_normalization: str = 'bf16_full_then_fp32_mrl'
    preprocessing_policy: str = 'default'

    @classmethod
    def from_model(cls, model):
        config = json.loads((Path(model) / 'config.json').read_text())
        return cls.from_config(config)

    @classmethod
    def from_config(cls, config):
        if not isinstance(config, dict):
            config = config.to_dict()
        audio = config['audio_config']
        inference = config.get('embedding_inference', {})
        def setting(name, default):
            return inference.get(name, config.get(name, default))
        processor_format = setting('processor_format',
            'export' if 'WeMMOmniEmbedding' in config.get('architectures', []) else 'legacy')
        if processor_format not in ('export', 'legacy'):
            raise ValueError('processor_format must be export or legacy')
        exported = processor_format == 'export'
        normalization = setting('pooling_normalization', 'bf16_full_then_fp32_mrl')
        if normalization not in ('bf16_prefix', 'bf16_full_then_fp32_mrl', 'fp32_prefix'):
            raise ValueError('Unsupported embedding pooling normalization')
        hidden = int(config['text_config']['hidden_size'])
        dimension = int(setting('embedding_dimension', hidden))
        if not 1 <= dimension <= hidden:
            raise ValueError('embedding_dimension must be within the hidden size')
        dimensions = setting('matryoshka_dimensions', setting('mrl_dimensions', None))
        if dimensions is None:
            dimensions = [size for size in (64, 128, 256, 512, 1024, 2048, 4096) if size <= dimension]
        if not setting('is_matryoshka', True):
            dimensions = []
        if (not isinstance(dimensions, (list, tuple))
                or any(type(size) is not int or not 1 <= size <= dimension for size in dimensions)):
            raise ValueError('Invalid Matryoshka dimensions')
        dimensions = tuple(sorted(set(dimensions) | {dimension}))
        return cls(exported_embeddings=exported,
                   mel_bins=int(audio.get('num_mel_bins', 80 if exported else 128)),
                   second_per_window=float(audio.get('second_per_window', .1)),
                   max_frames=int(setting('max_frames', 16 if exported else 64)),
                   max_tokens=int(setting('max_tokens', 8192 if exported else 20480)),
                   max_audio_seconds=setting('max_audio_seconds', 360 if exported else 300),
                   max_text_length=setting('max_text_length', None if exported else 8192),
                   hidden_size=hidden, output_dimension=dimension, mrl_dimensions=dimensions,
                   pooling_normalization=normalization,
                   preprocessing_policy=setting('preprocessing_policy', 'default'))
