"""One sampling policy controls the shared AV window and media token budget."""

import math
import warnings

MAX_ZIP_ENTRY_BYTES = 32 * 1024**2
MAX_ZIP_TOTAL_BYTES = 256 * 1024**2


def read_bounded_zip_entry(archive, name, *, max_entry_bytes=MAX_ZIP_ENTRY_BYTES, remaining_bytes=MAX_ZIP_TOTAL_BYTES):
    info = archive.getinfo(name)
    limit = min(max_entry_bytes, remaining_bytes)
    if limit < 0 or info.file_size > limit:
        raise ValueError('Decompressed ZIP media exceeds size limit')
    with archive.open(info, 'r') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('Decompressed ZIP media exceeds size limit')
    return data


class VideoAudioPolicy:
    def __init__(self, profiles=None, media_token_budget=4096,
                 max_frame_pixels=512 * 32 * 32, min_frame_pixels=4 * 32 * 32,
                 audio_sampling_rate=16000, audio_chunk_length=30,
                 second_per_window=0.2, zip_audio_fill_chunk=False,
                 sampling_mode=None, max_seconds=360, max_frames=64):
        # Accept historical config keys, but there is only one sampling algorithm.
        if profiles is not None or sampling_mode == 'profiles' or zip_audio_fill_chunk:
            warnings.warn('AV profiles/zip_audio_fill_chunk are retired; use max_seconds/max_frames',
                          FutureWarning, stacklevel=2)
        if sampling_mode not in (None, 'profiles', 'audio_duration'):
            raise ValueError('Unknown AV sampling mode: {}'.format(sampling_mode))
        self.max_seconds = float(max_seconds)
        self.max_frames = max_frames
        if not math.isfinite(self.max_seconds) or self.max_seconds <= 0:
            raise ValueError('AV max_seconds must be finite and positive')
        if not isinstance(max_frames, int) or max_frames < 2 or max_frames % 2:
            raise ValueError('AV max_frames must be an even integer >= 2')
        self.media_token_budget = int(media_token_budget)
        self.max_frame_pixels = int(max_frame_pixels)
        self.min_frame_pixels = int(min_frame_pixels)
        self.audio_sampling_rate = int(audio_sampling_rate)
        self.audio_chunk_length = int(audio_chunk_length)
        self.second_per_window = float(second_per_window)
        if not (0 < self.min_frame_pixels <= self.max_frame_pixels):
            raise ValueError('Invalid AV frame pixel limits')
        if self.audio_sampling_rate <= 0 or self.audio_chunk_length <= 0 or self.second_per_window <= 0:
            raise ValueError('Invalid AV audio configuration')
        self.tokens_per_audio_chunk = self.audio_chunk_length * round(1 / self.second_per_window)

    @property
    def decode_max_seconds(self):
        return self.max_seconds

    def window(self, video_start, video_end, audio_start, audio_end, is_zip=False):
        bounds = (video_start, video_end, audio_start, audio_end)
        if not all(math.isfinite(x) for x in bounds) or audio_end <= audio_start:
            raise ValueError('Invalid audiovisual time bounds')
        # Container tracks may have different valid origins (e.g. encoder delay).
        # Crop both on the same absolute timeline; do not shift either track.
        start = max(video_start, audio_start)
        original_common = min(video_end, audio_end) - start
        if original_common <= 0:
            raise ValueError('No positive common audiovisual window')
        end = min(audio_end, start + self.max_seconds)
        video_end = min(video_end, end)
        duration = video_end - start
        fps = min(1.0, self.max_frames / duration)
        frames = min(self.max_frames, max(1, math.ceil(duration * fps - 1e-7)))
        return dict(start=start, end=end, video_end=video_end, fps=fps, frames=frames,
                    original_audio_seconds=audio_end-audio_start,
                    audio_prefix_trimmed_seconds=start-audio_start,
                    original_common_seconds=original_common, truncated=end < audio_end)

    def budget(self, frames, audio_samples):
        chunk_samples = self.audio_sampling_rate * self.audio_chunk_length
        chunks = (audio_samples + chunk_samples - 1) // chunk_samples
        audio_tokens = int(chunks * self.tokens_per_audio_chunk)
        visual_tokens = self.media_token_budget - audio_tokens
        groups = (frames + 1) // 2
        max_pixels = min(self.max_frame_pixels, visual_tokens * 32 * 32 // groups)
        if audio_samples <= 0 or max_pixels < self.min_frame_pixels:
            raise ValueError('AV media budget cannot hold this audio and video window')
        return dict(audio_tokens=audio_tokens, visual_tokens=visual_tokens,
                    max_pixels=max_pixels, total_pixels=visual_tokens * 32 * 32)
