"""Use the release's media frontend and pool the last llama.cpp hidden state."""
import json
from pathlib import Path
import select
import struct
import subprocess
import tempfile
from threading import Lock


VISION_PREFIXES = ('model.visual.', 'model.language_model.visual.')
AUDIO_PREFIXES = ('model.audio.', 'model.language_model.audio.')
WEIGHT_FORMATS = ('Q4_K_M', 'Q6_K', 'Q8_0')


def select_language(package, weight_format=None):
    legacy = package / 'language.gguf'
    if weight_format == 'BF16' and legacy.is_file():
        return legacy
    if weight_format is not None and weight_format not in WEIGHT_FORMATS:
        raise ValueError(f'Choose one of the bundle formats: {", ".join(WEIGHT_FORMATS)}')
    language = package / f'language-{weight_format or "Q6_K"}.gguf'
    if language.is_file():
        return language
    if legacy.is_file():
        return legacy
    if weight_format is None:
        available = [package / f'language-{tier}.gguf' for tier in WEIGHT_FORMATS]
        available = [path for path in available if path.is_file()]
        if len(available) == 1:
            return available[0]
    raise FileNotFoundError(language)


def token_embedding_offset(language, shape, weight_format=None):
    from gguf import GGUFEndian, GGMLQuantizationType, GGUFReader, LlamaFileType

    reader = GGUFReader(language)
    if weight_format is not None:
        file_type = reader.get_field('general.file_type')
        if file_type is None or file_type.contents() != LlamaFileType[f'MOSTLY_{weight_format}']:
            raise ValueError(f'{language.name} does not contain {weight_format} weights')
    table = next((tensor for tensor in reader.tensors if tensor.name == 'token_embd.weight'), None)
    if (reader.endianess != GGUFEndian.LITTLE or table is None
            or table.tensor_type != GGMLQuantizationType.BF16
            or tuple(reversed(table.shape)) != shape or table.n_bytes != 2 * shape[0] * shape[1]):
        raise ValueError(f'Invalid BF16 token embedding table in {language.name}')
    return table.data_offset


class MediaFrontend:
    def __init__(self, package, device, language, weight_format=None):
        import numpy as np
        import torch
        from safetensors import safe_open
        from transformers import BertConfig, WhisperConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        from transformers.initialization import no_init_weights

        def load_package_class(name):
            return get_class_from_dynamic_module(name, str(package), local_files_only=True)

        WhisperEncoder = load_package_class('h5_modeling_whisper.WhisperEncoder')

        config = json.loads((package / 'config.json').read_text())
        self.moe = config['text_config']['model_type'] == 'qwen3_5_moe_text'
        if self.moe:
            from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeVisionConfig as VisionConfig
            from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeVisionModel as VisionModel
        else:
            VisionConfig = load_package_class('configuration_qwen3_5.Qwen3_5VisionConfig')
            VisionModel = load_package_class('modeling_qwen3_5.Qwen3_5VisionModel')

        self.config = config
        self.device = torch.device(device)
        text = config['text_config']
        shape = (text['vocab_size'], text['hidden_size'])
        offset = token_embedding_offset(language, shape, weight_format)
        # Map the protected BF16 token table directly from the selected GGUF.
        tokens = np.memmap(language, dtype='<u2', mode='c', offset=offset, shape=shape)
        self.token_embeddings = torch.from_numpy(tokens).view(torch.bfloat16).to(self.device)
        raw_audio = config['audio_config']
        audio = WhisperConfig(**{key: value for key, value in raw_audio.items() if key != 'qformer_config'})
        audio.qformer_config = BertConfig(**raw_audio['qformer_config'])
        with no_init_weights():
            # Construct CPU frequency buffers with the same dtype as HF, then move the loaded modules.
            self.visual = VisionModel._from_config(VisionConfig(**config['vision_config']),
                                                  dtype=torch.bfloat16, attn_implementation='sdpa')
            self.audio = WhisperEncoder._from_config(audio, dtype=torch.bfloat16, attn_implementation='sdpa')
        vision_weights, audio_weights = {}, {}
        with safe_open(package / 'frontend.safetensors', framework='pt', device='cpu') as checkpoint:
            for name in checkpoint.keys():
                for prefix in VISION_PREFIXES:
                    if name.startswith(prefix):
                        vision_weights[name.removeprefix(prefix)] = checkpoint.get_tensor(name)
                for prefix in AUDIO_PREFIXES:
                    if name.startswith(prefix):
                        key = name.removeprefix(prefix)
                        if key.startswith('qformer.'):
                            if key.endswith('.gamma'):
                                key = key.removesuffix('.gamma') + '.weight'
                            elif key.endswith('.beta'):
                                key = key.removesuffix('.beta') + '.bias'
                        if key in audio_weights:
                            raise ValueError(f'Duplicate frontend weight {key}')
                        audio_weights[key] = checkpoint.get_tensor(name)
        self.visual.load_state_dict(vision_weights, strict=True, assign=True)
        self.audio.load_state_dict(audio_weights, strict=True, assign=True)
        self.visual.eval().to(self.device)
        self.audio.eval().to(self.device)

    def prepare(self, inputs):
        import torch

        ids = inputs['input_ids']
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
            raise ValueError('Expected a nonempty single input')
        mask = inputs['attention_mask']
        if mask.shape != ids.shape or not bool(mask.all()):
            raise ValueError('Supply a single unpadded input')
        positions = inputs['position_ids']
        if positions.shape not in ((3, 1, ids.shape[1]), (4, 1, ids.shape[1])):
            raise ValueError('Expected canonical Qwen3.5 MRoPE positions')
        # HF may prepend a separate text axis. llama.cpp needs t/h/w plus a zero lane.
        positions = positions[-3:, 0, :].to(torch.int32).cpu()
        positions = torch.cat((positions, torch.zeros_like(positions[:1])), dim=0)
        with torch.inference_mode():
            ids = ids[0].to(self.device)
            embeddings = torch.nn.functional.embedding(ids, self.token_embeddings)

            def insert(key, features):
                where = ids == self.config[key + '_token_id']
                count = int(where.sum())
                if features is None:
                    if count:
                        raise ValueError(f'Missing {key} features for {count} placeholders')
                    return
                if features.shape[-1] != embeddings.shape[-1]:
                    raise ValueError(f'{key} embedding dimension mismatch')
                features = features.reshape(-1, embeddings.shape[-1])
                if features.shape[0] != count:
                    raise ValueError(f'{key} placeholder count differs from encoder output')
                embeddings[where] = features.to(embeddings)

            for name, key, grid in (
                ('image', 'pixel_values', 'image_grid_thw'),
                ('video', 'pixel_values_videos', 'video_grid_thw'),
            ):
                features = None
                if inputs.get(key) is not None:
                    features = self.visual(inputs[key].to(self.device, self.visual.dtype),
                                           grid_thw=inputs[grid].to(self.device), return_dict=True).pooler_output
                insert(name, features)
            audio = inputs.get('audio_feature')
            if audio is not None:
                audio = audio.to(self.device, self.audio.dtype)
                audio = torch.cat([self.audio(chunk) for chunk in audio.split(32 if self.moe else 8)])
            insert('audio', audio)
        return embeddings.float().cpu().numpy(), positions.numpy()


class GGUFEmbedder:
    """One persistent llama.cpp worker. Calls on the same instance serialize."""
    def __init__(self, package, runner, *, device='cpu', gpu_layers=0, threads=8, context=None,
                 batch=512, timeout=900, weight_format=None):
        from patch.common.embedding_profile import EmbeddingProfile
        from .transport import EmbeddingMediaProcessor

        self.root = Path(package).resolve()
        language = select_language(self.root, weight_format)
        if language.name != 'language.gguf':
            weight_format = language.stem.removeprefix('language-')
        self.profile = EmbeddingProfile.from_model(self.root)
        self.context = self.profile.max_tokens if context is None else context
        if not 0 < self.context <= self.profile.max_tokens or min(threads, batch, timeout) <= 0 or gpu_layers < 0:
            raise ValueError('Invalid worker settings')
        self.timeout = timeout
        self._lock = Lock()
        self.processor = EmbeddingMediaProcessor(self.root, max_tokens=self.context)
        self.frontend = MediaFrontend(self.root, device, language, weight_format)
        self._log = tempfile.TemporaryFile(mode='w+b')
        try:
            self._worker = subprocess.Popen(
                [str(Path(runner).resolve()), str(language), str(gpu_layers),
                 str(threads), str(self.context), str(min(batch, self.context))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, text=True,
            )
            self._expect('READY')
        except BaseException:
            self.close()
            raise

    def _expect(self, expected):
        if not select.select([self._worker.stdout], [], [], self.timeout)[0]:
            self._worker.kill()
            self._worker.wait()
            raise TimeoutError('llama.cpp embedding worker timed out')
        if self._worker.stdout.readline().strip() != expected:
            self._log.seek(max(0, self._log.seek(0, 2) - 4096))
            raise RuntimeError(self._log.read(4096).decode(errors='replace'))

    def encode_prepared(self, inputs, dim=None, *, normalize=True):
        import numpy as np
        import torch
        from patch.common.wemm_embedding_pooling import pool_embedding

        if dim is not None and dim not in self.profile.mrl_dimensions:
            raise ValueError(f'Supported MRL dimensions: {self.profile.mrl_dimensions}')
        if inputs['input_ids'].shape[-1] > self.context:
            raise ValueError('Input exceeds GGUF context')
        with self._lock, tempfile.TemporaryDirectory(prefix='wemm-gguf-request-') as directory:
            embeddings, positions = self.frontend.prepare(inputs)
            path = Path(directory)
            with (path / 'input.bin').open('xb') as stream:
                stream.write(struct.pack('<8s2i', b'WEMMEMB1', *embeddings.shape))
                stream.write(embeddings.astype('<f4', copy=False).tobytes())
                stream.write(positions.astype('<i4', copy=False).tobytes())
            self._worker.stdin.write(directory + '\n')
            self._worker.stdin.flush()
            self._expect('OK')
            hidden = np.fromfile(path / 'last.f32', dtype='<f4')
            if hidden.size != self.profile.hidden_size or not np.isfinite(hidden).all():
                raise ValueError('Invalid llama.cpp hidden state')
        return pool_embedding(torch.from_numpy(hidden).unsqueeze(0), dim,
                              output_dimension=self.profile.output_dimension,
                              normalization=self.profile.pooling_normalization, normalize=normalize)

    def prepare(self, text='', *, image=None, video=None, audio=None, use_audio_in_video=False, **options):
        if video is not None and (audio is not None or use_audio_in_video):
            video = dict(video) if isinstance(video, dict) else {'url': video}
            if audio is not None:
                video['audio'], audio = audio, None
            if use_audio_in_video:
                video['use_audio'] = True
        return self.processor.encode(text, image=image, video=video, audio=audio, **options)

    def encode(self, text='', *, dim=None, **media):
        return self.encode_prepared(self.prepare(text, **media), dim)

    def close(self):
        worker = getattr(self, '_worker', None)
        if worker is not None:
            worker.stdin.close()
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
            worker.stdout.close()
        self._log.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
