"""Image/ZIP reading and reference-first encoded audio/video decoding."""
import io
import zipfile
from PIL import Image
from .codec import decode_audio, decode_video, resample_audio
from .io import MAX_ZIP_TOTAL_BYTES, read_zip_entry

def read_image(blob):
    with Image.open(io.BytesIO(blob)) as image:
        if image.format == "GIF":
            image.seek(image.n_frames // 2)
        if image.mode == "RGBA":
            background = Image.new("RGB", image.size, "white")
            background.paste(image, (0, 0), image)
            return background
        return image.convert("RGB")

def read_video(blob, extension, frames=16):
    if extension == "zip":
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            names = sorted(name for name in archive.namelist() if name.rsplit(".", 1)[-1].lower() in {"jpg", "jpeg", "png", "webp"})
            if not names:
                raise ValueError("Video zip has no image frames")
            if len(names) > frames:
                # Baseline uses Python round, not floor/linspace integer casting.
                indices = [int(round(index / (frames - 1) * (len(names) - 1))) for index in range(frames)] if frames > 1 else [0]
                names = [names[index] for index in indices]
            remaining = MAX_ZIP_TOTAL_BYTES
            images = []
            for name in names:
                entry = read_zip_entry(archive, name, remaining_bytes=remaining)
                remaining -= len(entry)
                images.append(read_image(entry))
        size = images[0].size
        return [image.resize(size, Image.Resampling.LANCZOS) if image.size != size else image for image in images]
    if extension not in {"mp4", "avi"}:
        raise ValueError(f"Unsupported training video extension: {extension}")
    return _load_frames_from_mp4(blob, num_frames=frames, fps=1)


def read_audio(blob, sample_rate=16000, max_seconds=None, *, return_metadata=False):
    decoded = decode_audio(blob, sample_rate, max_seconds, return_metadata=return_metadata)
    return (decoded[0], decoded[2]) if return_metadata else decoded[0]


def _resample(audio, source_rate, target_rate):
    return resample_audio(audio, source_rate, target_rate)


def _load_frames_from_mp4(video_bytes, num_frames=16, fps=1, force_sample=False, backend='torchcodec'):
    return decode_video(video_bytes, num_frames, fps, force_sample)


def load_audio_16k_from_bytes(blob, sample_rate=16000):
    return read_audio(blob, sample_rate)
