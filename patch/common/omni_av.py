"""Joint AV reader and ordered, independent video/audio message assembly."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

from .omni_av_policy import VideoAudioPolicy


class ReadVideoAudio:
    """Decode a container or 1fps frame ZIP with optional aligned external audio.

    Audio determines the retained window; video is sampled at <=1fps up to the
    configured frame cap. Audio after the final frame remains at the sequence end.
    TorchCodec is preferred; PyAV can decode the same AV request on failure.
    Missing tracks remain errors. Decoded media is scoped to this request.
    """

    def __init__(self, profiles=None, media_token_budget=4096,
                 max_frame_pixels=512 * 32 * 32, min_frame_pixels=4 * 32 * 32,
                 audio_sampling_rate=16000, audio_chunk_length=30, second_per_window=0.2,
                 input_key='videos', output_key='media_list', timeout=60, metadata_key=None,
                 zip_audio_fill_chunk=False, sampling_mode=None, max_seconds=360,
                 max_frames=64, decoder_path=None):
        self.config = dict(profiles=profiles, media_token_budget=media_token_budget,
                           max_frame_pixels=max_frame_pixels, min_frame_pixels=min_frame_pixels,
                           audio_sampling_rate=audio_sampling_rate, audio_chunk_length=audio_chunk_length,
                           second_per_window=second_per_window,
                           zip_audio_fill_chunk=zip_audio_fill_chunk,
                           sampling_mode=sampling_mode, max_seconds=max_seconds, max_frames=max_frames)
        self.policy = VideoAudioPolicy(**self.config)
        self.input_key, self.output_key = input_key, output_key
        self.timeout, self.metadata_key = timeout, metadata_key
        self.decoder_path = str(decoder_path or Path(__file__).with_name('omni_av_decode.py'))
        self.file_clients = {}

    def _local_path(self, uri, directory, media_dir=None, filename='source.media'):
        return os.path.abspath(os.path.join(media_dir, uri) if media_dir is not None else uri)

    def __call__(self, results):
        refs = results[self.input_key]
        if isinstance(refs, str):
            refs = [refs]
        audio_refs = results.get('audios') or []
        if isinstance(audio_refs, str):
            audio_refs = [audio_refs]
        if len(refs) != 1 or len(audio_refs) > 1:
            raise NotImplementedError('Joint AV expects one video and at most one aligned external audio')
        if results.get(self.output_key):
            raise NotImplementedError('Multi-asset AV budget allocation is not configured')
        with tempfile.TemporaryDirectory(prefix='wemm-video-audio-') as directory:
            path = self._local_path(refs[0], directory, results.get('media_dir'))
            output = os.path.join(directory, 'decoded.npz')
            command = [sys.executable, '-B', self.decoder_path,
                       '--path', path, '--config', json.dumps(self.config), '--output', output]
            if audio_refs:
                audio_path = self._local_path(audio_refs[0], directory, results.get('media_dir'),
                                              filename='audio.media')
                command.extend(['--audio-path', audio_path])
            completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       timeout=self.timeout, check=False, cwd=directory)
            if completed.returncode:
                raise ValueError('AV decoder exited {}: {}'.format(
                    completed.returncode, completed.stderr.decode(errors='replace')[-1800:]))
            with np.load(output, allow_pickle=False) as data:
                frames = [Image.fromarray(x) for x in data['frames']]
                audio = data['audio'].copy()
                detail = json.loads(str(data['detail']))
        results[self.output_key] = [dict(
            type='video_audio', video=frames, audio=audio, sample_fps=detail['fps'],
            start_seconds=detail['start'],
            frame_timestamps=[float(t) - detail['start'] for t in detail['frame_pts']],
            min_pixels=self.policy.min_frame_pixels,
            max_pixels=detail['max_pixels'], total_pixels=detail['total_pixels'])]
        if self.metadata_key is not None:
            results[self.metadata_key] = detail
        return results



def read_joint_video(video, audio=None, *, max_frames=64, max_seconds=300, second_per_window=0.1):
    """Apply the 0.9B timeline policy with this checkpoint's audio dimensions.

    A separate waveform is aligned to video sample zero. Identical container
    bytes mean the original muxed tracks and retain their absolute stream PTS.
    """
    with tempfile.TemporaryDirectory(prefix='wemm-embedding-joint-') as directory:
        def local(source, name):
            if isinstance(source, (str, Path)):
                path = Path(source)
                if not path.is_file():
                    raise FileNotFoundError(path)
                return str(path.resolve())
            path = Path(directory) / name
            if isinstance(source, bytes):
                path.write_bytes(source)
            else:
                import soundfile as sf
                waveform, rate = source if isinstance(source, tuple) else (source, 16000)
                sf.write(path, np.asarray(waveform, dtype=np.float32), int(rate), format='WAV', subtype='FLOAT')
            return str(path)
        request = {'videos': [local(video, 'video.media')]}
        same_container = (audio is video or isinstance(video, bytes) and isinstance(audio, bytes) and video == audio
                          or isinstance(video, (str, Path)) and isinstance(audio, (str, Path)) and Path(video).resolve() == Path(audio).resolve())
        if audio is not None and not same_container:
            request['audios'] = [local(audio, 'audio.wav')]
        output = ReadVideoAudio(max_frames=max_frames, max_seconds=max_seconds,
                               second_per_window=second_per_window, media_token_budget=8192,
                               timeout=90)(request)
        return output['media_list'][0]
