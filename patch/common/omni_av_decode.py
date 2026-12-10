"""Isolated CPU AV worker with PyAV-first decoding and TorchCodec fallback."""

import argparse
import io
import json
import math
import re
import zipfile
from functools import partial

from importlib.metadata import version as codec_version_for

def codec_version():
    return codec_version_for("torchcodec")
import numpy as np
from PIL import Image

try:
    from .omni_av_policy import MAX_ZIP_TOTAL_BYTES, VideoAudioPolicy, read_bounded_zip_entry
    from .omni_av_resize import smart_resize
    from .codec import audio_decoder, video_decoder, stream_bounds, _decode_av_audio_torchcodec as decode_audio, video_frames_on_grid, decoder_mode, decode_chain
except ImportError:
    from omni_av_policy import MAX_ZIP_TOTAL_BYTES, VideoAudioPolicy, read_bounded_zip_entry
    from omni_av_resize import smart_resize
    from codec import audio_decoder, video_decoder, stream_bounds, _decode_av_audio_torchcodec as decode_audio, video_frames_on_grid, decoder_mode, decode_chain


def decode_media(path, config, audio_path=None):
    try:
        from .av_fallback import decode_media as pyav_decode
    except ImportError:
        from av_fallback import decode_media as pyav_decode
    pyav = ('PyAV', partial(pyav_decode, path, config, audio_path))
    torchcodec = ('TorchCodec', partial(_decode_media_torchcodec, path, config, audio_path))
    order = {'auto': (pyav, torchcodec), 'fallback': (pyav,), 'torchcodec': (torchcodec,)}
    (frames, waveform, detail), trace = decode_chain(order[decoder_mode()])
    trace.pop('decoder')  # The worker identifies ZIP combinations itself.
    return frames, waveform, detail | trace


def _decode_media_torchcodec(path, config, audio_path=None):
    if zipfile.is_zipfile(path):
        if audio_path is None:
            raise ValueError('Joint frame ZIP requires aligned external audio')
        return decode_external(path, audio_path, config, is_zip=True)
    if audio_path is not None:
        return decode_external(path, audio_path, config, is_zip=False)
    policy = VideoAudioPolicy(**config)
    video = video_decoder(path).metadata
    audio = audio_decoder(path).metadata
    video_start, video_end = stream_bounds(video)
    audio_start, audio_end = stream_bounds(audio)
    plan = policy.window(video_start, video_end, audio_start, audio_end)
    start, end, fps, count = (plan[k] for k in ('start', 'end', 'fps', 'frames'))
    waveform, first_pts = decode_audio(path, policy.audio_sampling_rate, start=start, end=end)
    cursor = first_pts + len(waveform)/policy.audio_sampling_rate
    if abs(first_pts-start)>0.002 or abs(cursor-end)>0.002:
        raise ValueError('Decoded audio does not cover the requested common window')
    budget = policy.budget(count, len(waveform))
    height, width = smart_resize(video.height, video.width, factor=32,
        min_pixels=policy.min_frame_pixels, max_pixels=budget['max_pixels'])
    frames, sampled_pts, grid = decode_video_frames(path,start,plan.get('video_end',end),fps,count,height,width)
    detail = dict(plan, **budget, audio_samples=len(waveform), audio_first_pts=first_pts,
        audio_end_pts=cursor, frame_pts=sampled_pts, sampling_grid=grid.tolist(),
        frame_hw=[height,width], decoder='TorchCodec', torchcodec_version=codec_version(),
        resize_policy='rgb_bicubic' if (video.height, video.width) != (height, width) else 'none')
    return np.stack(frames), waveform, detail


def decode_video_frames(path, start, end, fps, count, height, width):
    return video_frames_on_grid(path,start,end,fps,count,height,width)


def decode_external_audio(path, sample_rate, max_seconds):
    return decode_audio(path,sample_rate,max_seconds)[0]


def decode_external(path, audio_path, config, is_zip):
    policy = VideoAudioPolicy(**config)
    waveform = decode_external_audio(audio_path, policy.audio_sampling_rate,
                                     policy.decode_max_seconds)
    if is_zip:
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if not n.startswith('__MACOSX/')
                     and n.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp'))]
            names.sort(key=lambda n: [int(p) if p.isdigit() else p.lower()
                                      for p in re.split(r'(\d+)', n)])
            if not names:
                raise ValueError('No frames in ZIP')
            first_frame = read_bounded_zip_entry(archive, names[0])
            with Image.open(io.BytesIO(first_frame)) as image:
                original_width, original_height = image.size
        video_start, video_seconds = 0.0, float(len(names))
    else:
        metadata = video_decoder(path).metadata
        video_start, video_end = stream_bounds(metadata)
        video_seconds = video_end - video_start
        original_height, original_width = metadata.height, metadata.width
    plan = policy.window(0, video_seconds, 0, len(waveform) / policy.audio_sampling_rate, is_zip=is_zip)
    common_samples = math.ceil(plan['video_end'] * policy.audio_sampling_rate - 1e-6)
    audio_samples = math.ceil(plan['end'] * policy.audio_sampling_rate - 1e-6)
    waveform = waveform[:audio_samples].copy()
    budget = policy.budget(plan['frames'], len(waveform))
    height, width = smart_resize(original_height, original_width, factor=32,
                                 min_pixels=policy.min_frame_pixels, max_pixels=budget['max_pixels'])
    grid = np.arange(plan['frames']) / plan['fps']
    if is_zip:
        # Uniformly choose source frames on the ZIP's 1fps grid; keep their PTS.
        indices = np.minimum(np.rint(grid).astype(int), len(names) - 1)
        frames = []
        remaining = MAX_ZIP_TOTAL_BYTES
        with zipfile.ZipFile(path) as archive:
            for index in indices:
                entry = read_bounded_zip_entry(archive, names[index], remaining_bytes=remaining)
                remaining -= len(entry)
                with Image.open(io.BytesIO(entry)) as image:
                    frames.append(np.asarray(image.convert('RGB').resize(
                        (width, height), Image.Resampling.BICUBIC)))
        sampled_pts = indices.tolist()
    else:
        frames, sampled_pts, _ = decode_video_frames(
            path, video_start, video_start + plan.get('video_end', plan['end']),
            plan['fps'], plan['frames'], height, width)
        sampled_pts = [p - video_start for p in sampled_pts]
    detail = dict(plan, **budget, audio_samples=len(waveform), audio_first_pts=0.0,
                  audio_end_pts=len(waveform) / policy.audio_sampling_rate,
                  frame_pts=sampled_pts, sampling_grid=grid.tolist(), frame_hw=[height, width],
                  decoder='ZIP+TorchCodec' if is_zip else 'TorchCodec', torchcodec_version=codec_version(),
                  resize_policy='rgb_bicubic' if (original_height, original_width) != (height, width) else 'none',
                  external_audio=True, video_origin_pts=video_start,
                  audio_tail_samples=max(0, len(waveform) - common_samples))
    return np.stack(frames), waveform, detail


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--audio-path')
    args = parser.parse_args()
    frames, audio, detail = decode_media(args.path, json.loads(args.config), args.audio_path)
    np.savez(args.output, frames=frames, audio=audio, detail=json.dumps(detail))
