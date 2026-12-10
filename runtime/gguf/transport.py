"""Original-media transport shared by all embedding checkpoint profiles."""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import uuid
from patch.common.preprocessing import EmbeddingInputProcessor

_LOCK = threading.RLock()


def _plain_text(text):
    if not isinstance(text, str):
        raise ValueError('Supply original text, not prepared token IDs')
    if text.lstrip('\n').startswith('<|im_start|>user\n'):
        text = text.lstrip('\n').removesuffix('<embedding>')[len('<|im_start|>user\n'):]
        if text.endswith('<|im_end|>\n'):
            text = text[:-len('<|im_end|>\n')]
        elif text.endswith('<|im_end|>'):
            text = text[:-len('<|im_end|>')]
        else:
            raise ValueError('Embedding chat requires one user turn without a generation prompt')
    return text


class EmbeddingMediaProcessor(EmbeddingInputProcessor):
    def _local(self, value, kind, directory):
        from PIL import Image
        if isinstance(value, dict):
            if 'wemm_inputs' in value:
                raise ValueError('Supply original media, not prepared features')
            value = value.get('url', value.get('path'))
        if isinstance(value, Path):
            value = str(value)
        if isinstance(value, str):
            if value.startswith('file://'):
                from urllib.parse import unquote, urlparse
                value = unquote(urlparse(value).path)
            elif value.startswith(('http://', 'https://')):
                import requests
                response = requests.get(value, timeout=(10, 120))
                response.raise_for_status()
                value = response.content
            elif value.startswith('data:'):
                from urllib.parse import unquote_to_bytes
                import base64
                head, sep, data = value.partition(',')
                if not sep:
                    raise ValueError('Malformed media data URI')
                value = base64.b64decode(data, validate=True) if head.endswith(';base64') else unquote_to_bytes(data)
            if isinstance(value, str):
                path = Path(value)
                if not path.is_file():
                    raise FileNotFoundError(path)
                return str(path.resolve())
        stem = Path(directory) / uuid.uuid4().hex
        if isinstance(value, Image.Image):
            target = stem.with_suffix('.png')
            value.save(target)
            return str(target)
        if isinstance(value, tuple) and len(value) == 2 and kind == 'audio':
            import numpy as np
            import soundfile as sf
            wave, rate = value
            target = stem.with_suffix('.wav')
            sf.write(target, np.asarray(wave, dtype=np.float32), int(rate), subtype='FLOAT')
            return str(target)
        if isinstance(value, bytes):
            suffix = '.zip' if value[:4] == b'PK\x03\x04' else {'video': '.mp4', 'audio': '.wav', 'image': '.jpg'}[kind]
            target = stem.with_suffix(suffix)
            target.write_bytes(value)
            return str(target)
        raise ValueError('Supply original URL/path/bytes, an image, or a decoded audio tuple')

    def encode(self, text='', *, image=None, video=None, audio=None, conversation=None, instruction=None):
        import numpy as np
        from PIL import Image
        with _LOCK, tempfile.TemporaryDirectory(prefix='wemm-embedding-media-') as directory:
            tokenized = not isinstance(text, str)
            if tokenized:
                if not isinstance(text, list) or not all(type(token) is int for token in text):
                    raise ValueError('Supply original text or framework text token IDs')
                text = self.tokenizer.decode(text, skip_special_tokens=False,
                    clean_up_tokenization_spaces=False).removesuffix('<embedding>')
            rendered = text.lstrip('\n').startswith('<|im_start|>user\n')
            text = _plain_text(text)
            if instruction is not None and not isinstance(instruction, str):
                raise ValueError('instruction must be text')
            if instruction is not None and conversation is not None:
                raise ValueError('Supply instruction with text/media, or supply conversation')
            media, frame_cap = [], self.max_frames
            frame_timestamps, sample_fps = None, 1.0
            if image is not None:
                if video is not None or audio is not None:
                    raise ValueError('Use one image or one video/audio input')
                media.append({'type': 'image', 'path': self._local(image, 'image', directory)})
            if video is not None:
                paired, use_audio, frames = None, False, None
                if isinstance(video, tuple) and len(video) == 2:
                    encoded, metadata = video
                    frame_cap = metadata.get('wemm_decode_kwargs', {}).get('num_frames', self.max_frames)
                    paired = metadata.get('audio_bytes')
                    use_audio = paired is not None
                    if metadata.get('wemm_original_media'):
                        if paired == encoded:
                            paired = None
                        video = encoded
                    elif self.profile.exported_embeddings or paired is not None:
                        raise ValueError('Joint AV requires original media with PTS, not sampled frames')
                    else:
                        frames = [Image.fromarray(np.asarray(frame).transpose(1, 2, 0)
                                  if np.asarray(frame).shape[0] == 3 else np.asarray(frame)) for frame in encoded]
                elif isinstance(video, dict):
                    options = video
                    frames = options.get('frames')
                    frame_timestamps = options.get('frame_timestamps')
                    sample_fps = options.get('sample_fps', 1.0)
                    frame_cap = options.get('max_frames', self.max_frames)
                    if type(frame_cap) is not int or frame_cap not in range(2, self.profile.max_frames+1, 2):
                        raise ValueError(f'max_frames must be an even integer from 2 to {self.profile.max_frames}')
                    for key in ('fps', 'num_frames', 'nframes'):
                        if key in options and options[key] != (1.0 if key == 'fps' else self.profile.max_frames):
                            raise ValueError(f'Embedding sampling is fixed to 1 fps / {self.profile.max_frames} frames')
                    video = options.get('url', options.get('path'))
                    paired = options.get('audio', options.get('audio_url'))
                    use_audio = bool(options.get('use_audio', False) or paired is not None)
                elif isinstance(video, list):
                    frames = video
                if audio is not None:
                    if use_audio:
                        raise ValueError('Use one paired audio source')
                    paired, audio, use_audio = audio, None, True
                if frames is not None:
                    if use_audio:
                        raise ValueError('Joint AV requires original container media to preserve PTS')
                    frames = [value if isinstance(value, Image.Image) else
                              Image.fromarray(value) if isinstance(value, np.ndarray) else
                              self._local(value, 'image', directory) for value in frames]
                    item = {'type': 'video', 'frames': frames, 'sample_fps': sample_fps}
                    if frame_timestamps is not None:
                        item['frame_timestamps'] = frame_timestamps
                else:
                    item = {'type': 'video_audio' if use_audio else 'video',
                            'path': self._local(video, 'video', directory)}
                if paired is not None:
                    if isinstance(paired, np.ndarray):
                        paired = (paired, 16000)
                    item['audio'] = self._local(paired, 'audio', directory)
                media.append(item)
            if audio is not None:
                if isinstance(audio, np.ndarray):
                    audio = (audio, 16000)
                media.append({'type': 'audio', 'path': self._local(audio, 'audio', directory)})
            sample = {'text': text, 'media': media, 'instruction': instruction or ''}
            if (rendered or not self.profile.exported_embeddings) and conversation is None:
                video_marker = '<video_audio>' if any(item['type']=='video_audio' for item in media) else '<video>'
                for expanded, short in (
                    ('<|vision_start|><|video_pad|><|audio_pad|><|vision_end|>', '<video_audio>'),
                    ('<|vision_start|><|video_pad|><|vision_end|>', video_marker),
                    ('<|vision_start|><|image_pad|><|vision_end|>', '<image>'),
                    ('<|audio_start|><|audio_pad|><|audio_end|>', '<audio>'),
                ):
                    text = text.replace(expanded, short)
                if media and not any(marker in text for marker in ('<image>', '<video>', '<video_audio>', '<audio>')):
                    separator = '\n' if self.profile.exported_embeddings else ''
                    text = separator.join(['<'+item['type']+'>' for item in media] + [text])
                sample = {'conversations': [{'from': 'human', 'value': text}], 'media': media}
                if instruction:
                    prefix = instruction + ('\n' if self.profile.exported_embeddings else '')
                    sample['conversations'][0].update(value=prefix + text,
                        _embedding_instruction={'prefix': prefix, 'move_to_tail': False})
            if conversation is not None:
                if text:
                    raise ValueError('Supply text or conversation, not both')
                sample['conversations'] = copy.deepcopy(conversation)
            processor = self if frame_cap == self.max_frames else EmbeddingInputProcessor(
                self.root, max_frames=frame_cap, max_tokens=self.max_tokens,
                max_audio_seconds=self.max_audio_seconds)
            inputs, trace = processor.prepare(sample, return_trace=True)
            target = os.environ.get('WEMM_OMNI_AUDIT_DIR')
            if target:
                import torch
                report = {'native_processor': __name__, 'text': text,
                    'conversation': sample.get('conversations'), 'trace': trace,
                    'prompt_token_ids': inputs['input_ids'][0].tolist(),
                    'inputs': {key: {'shape': list(value.shape), 'dtype': str(value.dtype),
                        'sha256': hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}
                        for key, value in inputs.items()}}
                root = Path(target)
                root.mkdir(parents=True, exist_ok=True)
                identity = uuid.uuid4().hex
                if os.environ.get('WEMM_OMNI_AUDIT_TENSORS') == '1':
                    path = root / (identity + '.pt')
                    print('NATIVE_INPUT_TENSOR_MANIFEST', str(path), 'bytes_before=0',
                          'tensor_bytes', sum(value.numel()*value.element_size() for value in inputs.values()), flush=True)
                    torch.save(dict(inputs), path)
                    report['tensor_file'] = str(path)
                (root / (identity + '.json')).write_text(json.dumps(report, ensure_ascii=False) + '\n')
            return inputs
