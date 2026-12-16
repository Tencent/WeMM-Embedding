"""Reference audio/video decoding with TorchCodec fallback."""
import math
import os
import sys
import warnings
from functools import partial
import numpy as np
from PIL import Image


def audio_decoder(source, *, sample_rate=None, num_channels=None):
    from torchcodec.decoders import AudioDecoder
    options = {key: value for key, value in
               dict(sample_rate=sample_rate, num_channels=num_channels).items() if value is not None}
    return AudioDecoder(source if isinstance(source, bytes) else str(source), **options)


def video_decoder(source):
    from torchcodec.decoders import VideoDecoder
    return VideoDecoder(source if isinstance(source, bytes) else str(source),
                        num_ffmpeg_threads=1, device='cpu', seek_mode='exact')


def stream_bounds(metadata):
    start = metadata.begin_stream_seconds
    # AudioStreamMetadata.begin_stream_seconds is hard-coded to 0 in
    # TorchCodec 0.10/0.11; retain the actual encoded track's header origin.
    if hasattr(metadata, 'num_channels'):
        header_start = metadata.begin_stream_seconds_from_header
        if header_start is not None:
            start = header_start
    end = getattr(metadata, 'end_stream_seconds', None)
    if end is None and start is not None and metadata.duration_seconds is not None:
        end = start + metadata.duration_seconds
    if start is None or end is None or not np.isfinite([start, end]).all() or end <= start:
        raise ValueError('Missing or invalid encoded stream time bounds')
    return float(start), float(end)


def resample_audio(waveform, source_rate, target_rate):
    waveform = np.asarray(waveform, dtype=np.float32)
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError('Audio sample rates must be positive')
    if source_rate != target_rate:
        import torch
        from torchaudio.functional import resample
        waveform = resample(torch.from_numpy(waveform).unsqueeze(0),
                            int(source_rate), int(target_rate)).squeeze(0).numpy()
    return np.asarray(waveform, dtype=np.float32)


def _decode_audio_torchcodec(source, sample_rate=16000, max_seconds=None, *, start=None, end=None):
    """Decode native channels/rate, average channels, then resample once.

    Keeping FFmpeg's implicit mono gain and resampler out of the decoder makes
    lossless WAV match the frozen arithmetic-mean/torchaudio input contract.
    Joint AV passes absolute stream PTS; standalone audio starts at its origin.
    """
    decoder = audio_decoder(source)
    return _audio_samples(decoder, sample_rate, max_seconds, start=start, end=end)


def _decode_av_audio_torchcodec(source, sample_rate=16000, max_seconds=None, *, start=None, end=None):
    """Match the original AV worker's FFmpeg mono conversion and resampling.

    Standalone audio retains arithmetic channel averaging and torchaudio.
    AV uses FFmpeg's channel coefficients and resampler in both decoders.
    """
    decoder = audio_decoder(source, sample_rate=sample_rate, num_channels=1)
    return _audio_samples(decoder, sample_rate, max_seconds, start=start, end=end)


def _audio_samples(decoder, sample_rate, max_seconds, *, start, end):
    origin, limit = stream_bounds(decoder.metadata)
    begin = origin if start is None else max(origin, float(start))
    stop = limit if end is None else min(limit, float(end))
    if max_seconds is not None:
        stop = min(stop, begin + float(max_seconds))
    if stop <= begin:
        raise ValueError('Empty requested audio range')
    samples = decoder.get_samples_played_in_range(begin, stop)
    data = samples.data.cpu().numpy().astype(np.float32, copy=False)
    if data.ndim != 2 or not data.shape[1]:
        raise ValueError('Expected nonempty [channels, samples] decoded audio')
    waveform = resample_audio(data.mean(axis=0), samples.sample_rate, sample_rate)
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError('Audio must contain finite, nonempty samples')
    return waveform, float(samples.pts_seconds)


def _decode_video_torchcodec(source, max_frames=16, fps=1, force_sample=False, *, return_metadata=False):
    """Preserve the existing pure-video frame-index sampling contract."""
    decoder = video_decoder(source)
    total, source_fps = int(decoder.metadata.num_frames), float(decoder.metadata.average_fps)
    if total < 1 or source_fps <= 0 or max_frames < 1 or fps <= 0:
        raise ValueError('Invalid video sampling metadata/options')
    indices = list(range(0, total, max(1, round(source_fps/fps))))
    if len(indices) > max_frames or force_sample:
        indices = ([round(i*(total-1)/(max_frames-1)) for i in range(max_frames)]
                   if max_frames > 1 else [0])
    data = decoder.get_frames_at(indices=indices).data.permute(0,2,3,1).contiguous().numpy()
    frames = [Image.fromarray(frame) for frame in data]
    if return_metadata:
        return frames, dict(frame_timestamps=[float(i) / source_fps for i in indices],
                            source_fps=source_fps, duration_seconds=total / source_fps)
    return frames


_DECODE_ERRORS = (ImportError, OSError, RuntimeError, ValueError, AttributeError, EOFError)


def decoder_mode():
    mode = os.environ.get('WEMM_MEDIA_DECODER', 'auto')
    if mode not in ('auto', 'torchcodec', 'fallback'):
        raise ValueError('WEMM_MEDIA_DECODER must be auto, torchcodec or fallback')
    return mode


def decode_chain(decoders):
    """Try decoders in order and report the backend that actually ran."""
    failures = []
    for index, (name, decoder) in enumerate(decoders):
        try:
            result = decoder()
        except Exception as error:
            # Some FFmpeg errors (e.g. a missing decoder) do not inherit a
            # builtin I/O exception. PyAV stays optional for the fallback.
            av_error = getattr(sys.modules.get('av.error'), 'FFmpegError', ())
            if not isinstance(error, _DECODE_ERRORS) and not isinstance(error, av_error):
                raise
            if index == len(decoders) - 1:
                if hasattr(error, 'add_note'):
                    for failure in failures:
                        error.add_note(f"{failure['decoder']}: {failure['reason']}: {failure['message']}")
                raise
            failures.append(dict(decoder=name, reason=type(error).__name__, message=str(error)[:240]))
            continue
        trace = dict(decoder=name)
        if failures:
            first = failures[0]
            trace.update(fallback_from=first['decoder'], fallback_reason=first['reason'],
                         fallback_message=first['message'], decoder_failures=failures)
            warnings.warn(f"{first['decoder']} decode failed; using {name}", RuntimeWarning, stacklevel=3)
        return result, trace


def decode_audio(source, sample_rate=16000, max_seconds=None, *, start=None, end=None, return_metadata=False):
    try:
        from .decoder_fallback import soundfile_audio, pyav_audio
    except ImportError:
        from decoder_fallback import soundfile_audio, pyav_audio
    torchcodec = ('TorchCodec', partial(_decode_audio_torchcodec, source, sample_rate,
                                       max_seconds, start=start, end=end))
    soundfile = ('SoundFile', partial(soundfile_audio, source, sample_rate, max_seconds, start, end, resample_audio))
    pyav = ('PyAV', partial(pyav_audio, source, sample_rate, max_seconds, start, end, resample_audio))
    order = {'auto': (soundfile, torchcodec, pyav), 'fallback': (soundfile, pyav), 'torchcodec': (torchcodec,)}
    (waveform, pts), trace = decode_chain(order[decoder_mode()])
    return (waveform, pts, trace) if return_metadata else (waveform, pts)


def decode_video(source, max_frames=16, fps=1, force_sample=False, *, return_metadata=False):
    try:
        from .decoder_fallback import pyav_video
    except ImportError:
        from decoder_fallback import pyav_video
    pyav = ('PyAV', partial(pyav_video, source, max_frames, fps, force_sample, True))
    torchcodec = ('TorchCodec', partial(_decode_video_torchcodec, source, max_frames, fps,
                                       force_sample, return_metadata=True))
    order = {'auto': (pyav, torchcodec), 'fallback': (pyav,), 'torchcodec': (torchcodec,)}
    (frames, metadata), trace = decode_chain(order[decoder_mode()])
    return (frames, metadata | trace) if return_metadata else frames


def video_frames_on_grid(source, start, end, fps, count, height, width):
    """Nearest decoded PTS on the unchanged 0.9B common-start sampling grid."""
    decoder = video_decoder(source)
    origin, limit = stream_bounds(decoder.metadata)
    grid = start + np.arange(count, dtype=np.float64)/fps
    query = np.clip(grid, origin, min(end, limit)-1e-7)
    previous = decoder.get_frames_played_at(seconds=query.tolist())
    next_times = np.minimum((previous.pts_seconds + previous.duration_seconds).numpy()+1e-7,
                            min(end,limit)-1e-7)
    following = decoder.get_frames_played_at(seconds=next_times.tolist())
    frames, points = [], []
    for i, wanted in enumerate(grid):
        left, right = float(previous.pts_seconds[i]), float(following.pts_seconds[i])
        choose_left = left >= start-1e-6 and abs(wanted-left) < abs(right-wanted)
        batch = previous if choose_left else following
        point = left if choose_left else right
        if point < start-1e-6 or point >= end+1e-6 or abs(point-wanted) > 1/fps+1e-6:
            raise ValueError('Video does not cover the requested timestamp grid')
        image = Image.fromarray(batch.data[i].permute(1,2,0).contiguous().numpy())
        if image.size != (width,height):image = image.resize((width,height), Image.Resampling.BICUBIC)
        frames.append(np.asarray(image));points.append(point)
    return frames, points, grid
