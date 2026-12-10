"""Backend-local PyAV fallback for audiovisual decoding."""
try:
    from .omni_av_policy import MAX_ZIP_TOTAL_BYTES, VideoAudioPolicy, read_bounded_zip_entry
    from .omni_av_resize import smart_resize
except ImportError:
    from omni_av_policy import MAX_ZIP_TOTAL_BYTES, VideoAudioPolicy, read_bounded_zip_entry
    from omni_av_resize import smart_resize
av = None

def _load_av():
    global av
    if av is None:
        import av
    return av

import io
import math
import re
import zipfile
import numpy as np
from PIL import Image

def track_bounds(path, container, stream):
    _load_av()
    if stream.start_time is not None and stream.duration is not None and (stream.duration > 0):
        start = float(stream.start_time * stream.time_base)
        return (start, start + float(stream.duration * stream.time_base))
    tag = re.fullmatch('(\\d+):([0-5]\\d):([0-5]\\d(?:\\.\\d+)?)', stream.metadata.get('DURATION', ''))
    if tag and stream.start_time is not None and ('matroska' in container.format.name.split(',')):
        start = float(stream.start_time * stream.time_base)
        h, minute, sec = tag.groups()
        end = 3600 * int(h) + 60 * int(minute) + float(sec)
        if end > start:
            return (start, end)
    first = last = last_end = None
    with av.open(path) as scan:
        for pkt in scan.demux(scan.streams[stream.index]):
            if pkt.pts is None or pkt.time_base is None:
                continue
            t = pkt.pts * pkt.time_base
            first = t if first is None else min(first, t)
            if last is None or t >= last:
                last = t
                last_end = t + pkt.duration * pkt.time_base if pkt.duration and pkt.duration > 0 else None
    if first is None or last_end is None or last_end <= first:
        raise ValueError(f'Missing verifiable {stream.type} time bounds')
    start = float(stream.start_time * stream.time_base) if stream.start_time is not None else float(first)
    if float(last_end) <= start:
        raise ValueError(f'Invalid {stream.type} end timestamp')
    return (start, float(last_end))

def decode_media(path, config, audio_path=None):
    _load_av()
    if zipfile.is_zipfile(path):
        if audio_path is None:
            raise ValueError('Joint frame ZIP requires aligned external audio')
        return decode_external(path, audio_path, config, is_zip=True)
    if audio_path is not None:
        return decode_external(path, audio_path, config, is_zip=False)
    policy = VideoAudioPolicy(**config)
    with av.open(path) as container:
        if len(container.streams.video) != 1 or len(container.streams.audio) != 1:
            raise ValueError('Joint AV input requires one video track and one audio track')
        video, audio = (container.streams.video[0], container.streams.audio[0])
        plan = policy.window(*track_bounds(path, container, video), *track_bounds(path, container, audio))
        original_height, original_width = (video.height, video.width)
    start, end, fps, count = (plan[k] for k in ('start', 'end', 'fps', 'frames'))
    sample_rate = policy.audio_sampling_rate
    pieces, cursor, audio_first_pts = ([], None, None)
    tolerance = 0.002
    with av.open(path) as container:
        stream = container.streams.audio[0]
        stream.codec_context.thread_count = 1
        resampler = av.AudioResampler(format='fltp', layout='mono', rate=sample_rate)

        def consume(frame):
            nonlocal cursor, audio_first_pts
            if frame.pts is None:
                raise ValueError('Missing decoded audio PTS')
            t = float(frame.pts * frame.time_base)
            values = frame.to_ndarray().reshape(-1)
            lo = max(0, math.ceil((start - t) * sample_rate - 1e-06))
            hi = min(len(values), math.ceil((end - t) * sample_rate - 1e-06))
            if hi <= lo:
                return
            actual = t + lo / sample_rate
            expected = start if cursor is None else cursor
            if abs(actual - expected) > tolerance:
                raise ValueError('Audio PTS discontinuity: actual={}, expected={}'.format(actual, expected))
            if audio_first_pts is None:
                audio_first_pts = actual
            pieces.append(values[lo:hi].copy())
            cursor = actual + (hi - lo) / sample_rate
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError('Missing source audio PTS')
            if float(frame.pts * frame.time_base) >= end + 0.1:
                break
            for output in resampler.resample(frame):
                consume(output)
        for output in resampler.resample(None):
            consume(output)
    if not pieces or abs(cursor - end) > tolerance:
        raise ValueError('Decoded audio does not cover the requested common window')
    waveform = np.concatenate(pieces)
    del pieces
    if abs(len(waveform) / sample_rate - (end - start)) > tolerance:
        raise ValueError('Cumulative audio timing drift')
    budget = policy.budget(count, len(waveform))
    height, width = smart_resize(original_height, original_width, factor=32, min_pixels=policy.min_frame_pixels, max_pixels=budget['max_pixels'])
    frames, sampled_pts, grid = decode_video_frames(path, start, plan.get('video_end', end), fps, count, height, width)
    detail = dict(plan, **budget, audio_samples=len(waveform), audio_first_pts=audio_first_pts, audio_end_pts=cursor, frame_pts=sampled_pts, sampling_grid=grid.tolist(), frame_hw=[height, width], decoder='PyAV', av_version=av.__version__)
    return (np.stack(frames), waveform, detail)

def decode_video_frames(path, start, end, fps, count, height, width):
    _load_av()
    frames, sampled_pts = ([], [])
    grid = start + np.arange(count) / fps
    previous = None
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1

        def append(frame, t):
            frames.append(frame.reformat(width=width, height=height, format='rgb24', interpolation='BICUBIC').to_ndarray())
            sampled_pts.append(t)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError('Missing video PTS')
            t = float(frame.pts * frame.time_base)
            if previous is not None and t <= previous[0]:
                raise ValueError('Non-monotonic video PTS')
            if t >= end:
                break
            while len(frames) < count and grid[len(frames)] <= t:
                wanted = grid[len(frames)]
                chosen = (t, frame)
                if previous is not None and previous[0] >= start and (wanted - previous[0] < t - wanted):
                    chosen = previous
                append(chosen[1], chosen[0])
            previous = (t, frame)
            if len(frames) == count:
                break
        if previous is not None:
            while len(frames) < count and 0 <= grid[len(frames)] - previous[0] <= 1 / fps:
                append(previous[1], previous[0])
    if len(frames) != count or max(abs(np.asarray(sampled_pts) - grid)) > 1 / fps:
        raise ValueError('Decoded video does not cover the requested sampling grid')
    return (frames, sampled_pts, grid)

def decode_external_audio(path, sample_rate, max_seconds):
    _load_av()
    'Bounded prefix decode; external wave sample zero aligns to video sample zero.'
    limit = math.ceil(max_seconds * sample_rate)
    pieces, count, origin = ([], 0, None)
    with av.open(path) as container:
        if len(container.streams.audio) != 1:
            raise ValueError('External audio requires exactly one audio track')
        stream = container.streams.audio[0]
        stream.codec_context.thread_count = 1
        resampler = av.AudioResampler(format='fltp', layout='mono', rate=sample_rate)

        def consume(frame):
            nonlocal count, origin
            if count >= limit:
                return
            if frame.pts is None:
                raise ValueError('Missing external audio PTS')
            t = float(frame.pts * frame.time_base)
            if origin is None:
                origin = t
            if abs(t - origin - count / sample_rate) > 0.002:
                raise ValueError('External audio PTS discontinuity')
            values = frame.to_ndarray().reshape(-1)[:limit - count]
            pieces.append(values.copy())
            count += len(values)
        for frame in container.decode(stream):
            for output in resampler.resample(frame):
                consume(output)
            if count >= limit:
                break
        for output in resampler.resample(None):
            consume(output)
    if not count:
        raise ValueError('Empty external audio')
    return np.concatenate(pieces)

def decode_external(path, audio_path, config, is_zip):
    _load_av()
    policy = VideoAudioPolicy(**config)
    waveform = decode_external_audio(audio_path, policy.audio_sampling_rate, policy.decode_max_seconds)
    if is_zip:
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if not n.startswith('__MACOSX/') and n.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp'))]
            names.sort(key=lambda n: [int(p) if p.isdigit() else p.lower() for p in re.split('(\\d+)', n)])
            if not names:
                raise ValueError('No frames in ZIP')
            first_frame = read_bounded_zip_entry(archive, names[0])
            with Image.open(io.BytesIO(first_frame)) as image:
                original_width, original_height = image.size
        video_start, video_seconds = (0.0, float(len(names)))
    else:
        with av.open(path) as container:
            if len(container.streams.video) != 1:
                raise ValueError('Joint AV requires exactly one video track')
            stream = container.streams.video[0]
            video_start, video_end = track_bounds(path, container, stream)
            video_seconds = video_end - video_start
            original_height, original_width = (stream.height, stream.width)
    plan = policy.window(0, video_seconds, 0, len(waveform) / policy.audio_sampling_rate, is_zip=is_zip)
    common_samples = math.ceil(plan['video_end'] * policy.audio_sampling_rate - 1e-06)
    audio_samples = math.ceil(plan['end'] * policy.audio_sampling_rate - 1e-06)
    waveform = waveform[:audio_samples].copy()
    budget = policy.budget(plan['frames'], len(waveform))
    height, width = smart_resize(original_height, original_width, factor=32, min_pixels=policy.min_frame_pixels, max_pixels=budget['max_pixels'])
    grid = np.arange(plan['frames']) / plan['fps']
    if is_zip:
        indices = np.minimum(np.rint(grid).astype(int), len(names) - 1)
        frames = []
        remaining = MAX_ZIP_TOTAL_BYTES
        with zipfile.ZipFile(path) as archive:
            for index in indices:
                entry = read_bounded_zip_entry(archive, names[index], remaining_bytes=remaining)
                remaining -= len(entry)
                with Image.open(io.BytesIO(entry)) as image:
                    frames.append(np.asarray(image.convert('RGB').resize((width, height), Image.Resampling.BICUBIC)))
        sampled_pts = indices.tolist()
    else:
        frames, sampled_pts, _ = decode_video_frames(path, video_start, video_start + plan.get('video_end', plan['end']), plan['fps'], plan['frames'], height, width)
        sampled_pts = [p - video_start for p in sampled_pts]
    detail = dict(plan, **budget, audio_samples=len(waveform), audio_first_pts=0.0, audio_end_pts=len(waveform) / policy.audio_sampling_rate, frame_pts=sampled_pts, sampling_grid=grid.tolist(), frame_hw=[height, width], decoder='ZIP+PyAV' if is_zip else 'PyAV', av_version=av.__version__, external_audio=True, video_origin_pts=video_start, audio_tail_samples=max(0, len(waveform) - common_samples))
    return (np.stack(frames), waveform, detail)
