"""Reference SoundFile/PyAV decoding with native-rate channel averaging."""
import io
import math
import numpy as np
import torch
from PIL import Image


def _source(value):
    return io.BytesIO(value) if isinstance(value, bytes) else str(value)


def soundfile_audio(source, sample_rate, max_seconds, start, end, resample):
    import soundfile as sf
    with sf.SoundFile(_source(source)) as handle:
        rate = int(handle.samplerate)
        begin = max(0.0, float(start or 0.0))
        stop = len(handle) / rate if end is None else min(len(handle) / rate, float(end))
        if max_seconds is not None:
            stop = min(stop, begin + float(max_seconds))
        if stop <= begin:
            raise ValueError('Empty requested audio range')
        first = min(len(handle), max(0, round(begin * rate)))
        handle.seek(first)
        # Preserve resampler context at a requested duration boundary.
        count = min(len(handle) - first, math.ceil((stop - first / rate + 1) * rate))
        channels = handle.read(frames=count, dtype='float32', always_2d=True)
    waveform = resample(channels.mean(axis=1), rate, sample_rate)
    waveform = waveform[:max(0, math.ceil((stop - first / rate) * sample_rate - 1e-6))]
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError('Audio must contain finite, nonempty samples')
    return waveform, first / rate


def pyav_audio(source, sample_rate, max_seconds, start, end, resample):
    import av
    pieces, first, cursor = [], None, None
    with av.open(_source(source)) as container:
        if not container.streams.audio:
            raise ValueError('No audio stream')
        stream = container.streams.audio[0]
        stream.codec_context.thread_count = 1
        rate = int(stream.codec_context.sample_rate)
        origin = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0
        begin = origin if start is None else max(origin, float(start))
        stop = float('inf') if end is None else float(end)
        if max_seconds is not None:
            stop = min(stop, begin + float(max_seconds))
        planar = av.AudioResampler(format='fltp', layout=stream.layout.name, rate=rate)

        def consume(frame):
            nonlocal first, cursor
            point = float(frame.pts * frame.time_base) if frame.pts is not None else (cursor or origin)
            data = frame.to_ndarray()
            lo = max(0, math.ceil((begin - point) * rate - 1e-6))
            hi = data.shape[1] if not math.isfinite(stop) else min(data.shape[1], math.ceil((stop - point) * rate - 1e-6))
            if hi <= lo:
                return
            actual = point + lo / rate
            if cursor is not None and abs(actual - cursor) > .002:
                raise ValueError('Audio PTS discontinuity')
            if first is None:
                first = actual
            pieces.append(data[:, lo:hi].copy())
            cursor = point + hi / rate

        for frame in container.decode(stream):
            if frame.pts is not None and float(frame.pts * frame.time_base) >= stop:
                break
            for output in planar.resample(frame):
                consume(output)
        for output in planar.resample(None):
            consume(output)
    if not pieces:
        raise ValueError('Empty requested audio range')
    waveform = resample(np.concatenate(pieces, axis=1).mean(axis=0), rate, sample_rate)
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError('Audio must contain finite, nonempty samples')
    return waveform, first


def pyav_video(source, max_frames, fps, force_sample, return_metadata):
    import av
    if max_frames < 1 or fps <= 0:
        raise ValueError('Invalid video sampling options')

    def open_video(container):
        if not container.streams.video:
            raise ValueError('No video stream')
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        return stream

    with av.open(_source(source)) as container:
        stream = open_video(container)
        total, source_fps = int(stream.frames or 0), float(stream.average_rate or 0)
    if not total or not (np.isfinite(source_fps) and source_fps > 0):
        first = last = None
        total = 0
        with av.open(_source(source)) as container:
            for frame in container.decode(open_video(container)):
                if frame.pts is not None:
                    last = float(frame.pts * frame.time_base)
                    if total == 0:
                        first = last
                total += 1
        if not total:
            raise ValueError('Video has no decodable frames')
        if not (np.isfinite(source_fps) and source_fps > 0):
            if total < 2 or first is None or last is None or last <= first:
                raise ValueError('Missing verifiable source FPS')
            source_fps = (total - 1) / (last - first)

    def sample(count):
        indices = range(0, count, max(1, round(source_fps / fps)))
        if len(indices) > max_frames or force_sample:
            indices = [round(i / max(1, max_frames - 1) * (count - 1)) for i in range(max_frames)]
        wanted, pictures = set(indices), {}
        actual = 0
        with av.open(_source(source)) as container:
            for index, frame in enumerate(container.decode(open_video(container))):
                actual += 1
                if index in wanted:
                    pictures[index] = Image.fromarray(frame.to_ndarray(format='rgb24'))
        return actual, list(indices), pictures

    actual, indices, pictures = sample(total)
    if not actual:
        raise ValueError('Empty video')
    if actual != total:
        total = actual
        actual, indices, pictures = sample(total)
        if actual != total:
            raise ValueError('Unstable frame count')
    frames = [pictures[index] for index in indices]
    if return_metadata:
        return frames, dict(frame_timestamps=[index / source_fps for index in indices],
                            source_fps=source_fps, duration_seconds=total / source_fps,
                            decoder='PyAV')
    return frames
