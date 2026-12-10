"""One configurable input pipeline for dense and MoE embedding checkpoints."""
from pathlib import Path
import copy
import math
import numpy as np
import torch
from PIL import Image
from .embedding_profile import EmbeddingProfile
from .processor_core import Qwen3VLOmniConversationsProcessor, get_rope_index_qwen3_5
from .media import read_audio, read_image, read_video
from .omni_av import ReadVideoAudio

MODEL_KEYS = {'input_ids', 'attention_mask', 'position_ids', 'pixel_values',
              'image_grid_thw', 'pixel_values_videos', 'video_grid_thw',
              'audio_feature', 'audio_lengths'}


class _WholeVideoPlaceholder:
    """Retain export-era whole-placeholder replacement on newer Transformers."""
    _wemm_export_video_placeholder = True

    def __init__(self, processor):
        self._processor = processor

    def __getattr__(self, name):
        return getattr(self._processor, name)

    def __call__(self, *args, **kwargs):
        if kwargs.get('videos') is not None and kwargs.get('text') is not None:
            def restore(text):
                return text.replace('<|vision_start|><|video_pad|><|vision_end|>', '<|video_pad|>')
            text = kwargs['text']
            kwargs['text'] = restore(text) if isinstance(text, str) else [restore(t) for t in text]
        return self._processor(*args, **kwargs)


class EmbeddingInputProcessor:
    def __init__(self, model_dir, max_frames=None, max_tokens=None,
                 max_text_length=None, max_audio_seconds=None):
        self.root = Path(model_dir).resolve()
        self.profile = EmbeddingProfile.from_model(self.root)
        if self.profile.preprocessing_policy == 'stage3_hf511':
            from transformers.utils.versions import require_version
            require_version('transformers==5.11.0', 'WeMM-Embedding-Omni preprocessing requires Transformers 5.11.0.')
        self.max_frames = self.profile.max_frames if max_frames is None else int(max_frames)
        self.max_tokens = self.profile.max_tokens if max_tokens is None else int(max_tokens)
        self.max_audio_seconds = self.profile.max_audio_seconds if max_audio_seconds is None else max_audio_seconds
        processor_options = dict(
            pretrained_model_name_or_path=str(self.root), build_labels=False,
            return_position_ids=True, skip_gpt_content=True,
            max_num_images=self.profile.max_frames, total_pixels=8192*32*32,
            default_sample_fps=1.0, max_token_length=self.max_tokens,
            second_per_window=self.profile.second_per_window,
            enable_video_timestamps=True,
            continuous_video_timestamps=False, continuous_audio_timestamps=False,
            continuous_media_timestamps=False, enable_internal_audio_processor=True,
            audio_processor_kwargs={'num_mel_bins': self.profile.mel_bins},
            audio_sampling_rate=16000, audio_chunk_length=30)
        self.processor = Qwen3VLOmniConversationsProcessor(**processor_options,
            max_text_length=self.profile.max_text_length if max_text_length is None else max_text_length,
            enable_audio_timestamps=False)
        self.audio_processor = Qwen3VLOmniConversationsProcessor(**processor_options,
            max_text_length=1024, enable_audio_timestamps=True, default_audio_sample_fps=.2)
        inner = self.processor.omni_processor.processor
        if (self.profile.exported_embeddings and self.profile.preprocessing_policy == 'default'
                and callable(getattr(inner, 'replace_video_token', None))
                and not getattr(inner, '_wemm_export_video_placeholder', False)):
            inner = _WholeVideoPlaceholder(inner)
            self.processor.omni_processor.processor = inner
            self.processor.processor = inner
        self.core = self.processor
        self.tokenizer = self.processor.tokenizer
        self.image_processor = self.processor.processor.image_processor
        self.video_processor = self.processor.processor.video_processor

    @staticmethod
    def _path(value, root):
        path = Path(value)
        path = path if path.is_absolute() else root / path
        if not path.is_file():
            raise FileNotFoundError(path)
        return str(path)

    def _audio(self, path):
        return read_audio(Path(path).read_bytes(), max_seconds=self.max_audio_seconds, return_metadata=True)

    def prepare(self, sample, media_root=None, return_trace=False):
        root = Path(media_root or self.root)
        media, markers, trace = [], [], []
        for spec in sample.get('media', []):
            kind = spec['type']
            if kind == 'image':
                image = spec.get('image')
                if image is None:
                    with Image.open(self._path(spec['path'], root)) as handle:
                        image = handle.convert('RGB')
                item = dict(type=kind, image=image, min_pixels=64*32*32, max_pixels=8192*32*32)
            elif kind == 'audio':
                wave = spec.get('array')
                if wave is None:
                    wave, metadata = self._audio(self._path(spec['path'], root))
                    trace.append(dict(media_index=len(media), **metadata))
                item = dict(type=kind, audio=wave[:int(self.max_audio_seconds*16000)])
            elif kind == 'video':
                if 'frames' in spec:
                    frames = []
                    for value in spec['frames']:
                        if isinstance(value, Image.Image):
                            frames.append(value)
                        else:
                            with Image.open(self._path(value, root)) as handle:
                                frames.append(handle.convert('RGB'))
                    if not 1 <= len(frames) <= self.max_frames:
                        raise ValueError('Explicit frames must contain 1..max_frames images')
                    frame_timestamps = spec.get('frame_timestamps')
                    if frame_timestamps is None:
                        frame_timestamps = [i / float(spec.get('sample_fps', 1.0)) for i in range(len(frames))]
                else:
                    from .video_frames import load_video_frames
                    frames, metadata = load_video_frames(self._path(spec['path'], root),
                        max_frames=self.max_frames, fps=1, return_metadata=True)
                    frame_timestamps = metadata['frame_timestamps']
                    trace.append(dict(media_index=len(media), **metadata))
                frame_timestamps = [float(t) for t in frame_timestamps]
                if (len(frame_timestamps) != len(frames)
                        or any(not math.isfinite(t) or t < 0 for t in frame_timestamps)
                        or any(b < a for a, b in zip(frame_timestamps, frame_timestamps[1:]))):
                    raise ValueError('frame_timestamps must be finite, ordered, and match the video frames')
                item = dict(type=kind, video=frames, min_pixels=4*32*32,
                            max_pixels=256*32*32, total_pixels=8192*32*32,
                            frame_timestamps=frame_timestamps,
                            sample_fps=float(spec.get('sample_fps', 1.0)))
            elif kind == 'video_audio':
                request = {'videos': [self._path(spec['path'], root)]}
                if spec.get('audio'):
                    request['audios'] = [self._path(spec['audio'], root)]
                decoded = ReadVideoAudio(max_frames=self.max_frames,
                    max_seconds=self.max_audio_seconds, second_per_window=self.profile.second_per_window,
                    media_token_budget=8192, timeout=90, metadata_key='decode_metadata')(request)
                item = decoded['media_list'][0]
                trace.append(dict(media_index=len(media), **decoded['decode_metadata']))
            else:
                raise ValueError('Unknown media type: ' + kind)
            markers.append('<' + kind + '>')
            media.append(item)
        if 'conversations' in sample:
            conversations = copy.deepcopy(sample['conversations'])
        else:
            parts = [str(sample.get('instruction', '')), *markers, str(sample.get('text', ''))]
            content = '\n'.join(part for part in parts if part) if self.profile.exported_embeddings else ''.join(parts)
            conversations = [{'from': 'human', 'value': content}]
            instruction = str(sample.get('instruction', ''))
            if instruction:
                conversations[0]['_embedding_instruction'] = dict(
                    prefix=instruction + ('\n' if self.profile.exported_embeddings else ''), move_to_tail=False)
        standalone_audio = bool(media) and all(item['type'] == 'audio' for item in media)
        processor = self.audio_processor if standalone_audio else self.processor
        output = processor({'conversations': conversations, 'media_list': media})
        keys = MODEL_KEYS if self.profile.exported_embeddings else MODEL_KEYS - {'audio_lengths'}
        inputs = {key: value for key, value in output.items() if key in keys and value is not None}
        if inputs['input_ids'].ndim == 1:
            inputs['input_ids'] = inputs['input_ids'].unsqueeze(0)
        if not self.profile.exported_embeddings and 'video_grid_thw' in inputs:
            ids = inputs['input_ids'][0]
            starts = (ids == 248053).nonzero().flatten().tolist()
            ends = (ids == 248054).nonzero().flatten().tolist()
            frames = int(inputs['video_grid_thw'][:, 0].sum())
            if (len(starts)==frames+1 and len(ends)==frames+1 and len(ends)>=2
                    and ends[-1]==ends[-2]+1 and ids[starts[0]+1].item()!=248057):
                keep = [index for index in range(ids.numel()) if index not in (starts[0], ends[-1])]
                inputs['input_ids'] = inputs['input_ids'][:, keep]
                inputs['position_ids'], _ = get_rope_index_qwen3_5(
                    self.image_processor.merge_size, input_ids=inputs['input_ids'], video_grid_thw=inputs['video_grid_thw'])
        if not self.profile.exported_embeddings:
            inputs['attention_mask'] = inputs['input_ids'].ne(self.tokenizer.pad_token_id)
            if 'audio_feature' in inputs and inputs['audio_feature'].ndim == 4:
                inputs['audio_feature'] = inputs['audio_feature'][0]
        elif inputs['attention_mask'].ndim == 1:
            inputs['attention_mask'] = inputs['attention_mask'].unsqueeze(0)
        if inputs['position_ids'].ndim == 2:
            inputs['position_ids'] = inputs['position_ids'].unsqueeze(1)
        if 'audio_lengths' in inputs and not torch.is_tensor(inputs['audio_lengths']):
            inputs['audio_lengths'] = torch.as_tensor(inputs['audio_lengths'], dtype=torch.long)
        if inputs['input_ids'].shape[1] > self.max_tokens:
            raise ValueError('Input exceeds max_tokens; no silent truncation')
        if inputs['input_ids'][0, -1] != self.tokenizer.convert_tokens_to_ids('<embedding>'):
            raise ValueError('Missing final embedding token')
        return (inputs, trace) if return_trace else inputs
