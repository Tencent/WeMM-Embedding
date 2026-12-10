"""Media loading utilities for multimodal models.

This module provides functions to load images and videos from various sources:
- Local files
- ZIP archives (for video frames)
- MP4/AVI/MOV video files

Key Functions:
- load_image(): Load a single image
- load_video_frames(): Load video frames (supports ZIP and MP4)
- read_media_from_path(): Low-level byte reader
"""

import logging
import os
import zipfile
from io import BytesIO
from typing import Any, List, Optional, Tuple, Union

from PIL import Image

from .io import MAX_ZIP_TOTAL_BYTES, read_zip_entry

logger = logging.getLogger(__name__)


def read_media_from_path(path: Union[str, bytes], media_dir: Optional[str] = None) -> Optional[bytes]:
    if isinstance(path, bytes):
        return path
    if not isinstance(path, str):
        return None
    try:
        with open(os.path.join(media_dir or '', path), 'rb') as stream:
            return stream.read()
    except OSError:
        return None


def load_image(image_path: str, media_dir: Optional[str] = None) -> Image.Image:
    """Load an image file as RGB.

    Args:
        image_path: Image file path.
        media_dir: Optional media root directory.

    Returns:
        PIL.Image object.

    Raises:
        ValueError: If loading or decoding fails.
    """
    image_bytes = read_media_from_path(image_path, media_dir)
    if image_bytes is None:
        raise ValueError(f"Failed to load image: {image_path}")

    try:
        return Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        raise ValueError(f"Error opening image {image_path}: {e}") from e


def load_video_frames(
    video_path: Union[str, bytes],
    media_dir: Optional[str] = None,
    max_frames: int = 16,
    sampler: str = 'uniform',
    fps: int = 1,
    resize_to_same_size: bool = True,
    backend: str = 'torchcodec',
    return_metadata: bool = False,
) -> Union[List[Image.Image], Tuple[List[Image.Image], dict[str, Any]]]:
    """Load video frames from a ZIP archive or encoded video container.

    Args:
        video_path: Video file path or raw bytes.
        media_dir: Optional media root directory.
        max_frames: Maximum number of frames to sample.
        sampler: Sampling strategy ('uniform' or 'random').
        fps: Target frame rate for container decoding.
        resize_to_same_size: Whether to resize all frames to match the first frame.
        backend: Video decoding backend.
        return_metadata: Whether to return sampling metadata alongside frames.

    Returns:
        List of PIL.Image frames, or (frames, metadata) when return_metadata is True.

    Raises:
        ValueError: If video decoding fails or produces no frames.
        FileNotFoundError: If video_path does not exist.
    """
    if media_dir and isinstance(video_path, str) and not os.path.isabs(video_path):
        video_path = os.path.join(media_dir, video_path)

    if isinstance(video_path, bytes):
        video_bytes = video_path
    elif os.path.exists(video_path):
        with open(video_path, 'rb') as f:
            video_bytes = f.read()
    else:
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if not video_bytes:
        raise ValueError(f"Empty video file: {video_path}")

    path_lower = str(video_path).lower()

    if path_lower.endswith('.zip') or video_bytes[:4] == b'PK\x03\x04':
        frames = _load_frames_from_zip(
            video_bytes,
            num_frames=max_frames,
            sampler=sampler,
            resize_to_same_size=resize_to_same_size,
            return_metadata=return_metadata,
        )
    elif path_lower.endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm')):
        frames = _load_frames_from_mp4(
            video_bytes,
            num_frames=max_frames,
            fps=fps,
            backend=backend,
            return_metadata=return_metadata,
        )
    else:
        raise ValueError(f"Unsupported video format: {video_path}")

    if not (frames[0] if return_metadata else frames):
        raise ValueError(f"No frames extracted from video: {video_path}")

    return frames


def _load_frames_from_zip(
    zip_bytes: bytes,
    num_frames: int = 16,
    sampler: str = 'uniform',
    resize_to_same_size: bool = True,
    allow_suffixes: tuple = ('jpg', 'jpeg', 'png', 'webp'),
    return_metadata: bool = False,
) -> Union[List[Image.Image], Tuple[List[Image.Image], dict[str, Any]]]:
    """Read video frames from a ZIP archive with bounded decompression."""
    frames, timestamps = [], []
    if num_frames < 1:
        raise ValueError('num_frames must be positive')

    try:
        zip_buffer = BytesIO(zip_bytes)
        with zipfile.ZipFile(zip_buffer, 'r') as zip_file:
            image_files = []
            for filename in zip_file.namelist():
                suffix = filename.split('.')[-1].lower()
                if suffix in allow_suffixes:
                    image_files.append(filename)

            image_files = sorted(image_files)

            if not image_files:
                raise ValueError("No valid image files found in ZIP")

            total_frames = len(image_files)

            if total_frames > num_frames:
                if sampler == 'uniform':
                    indices = [
                        int(round((i / (num_frames - 1)) * (total_frames - 1))) if num_frames > 1 else 0
                        for i in range(num_frames)
                    ]
                elif sampler == 'random':
                    import random
                    indices = sorted(random.sample(range(total_frames), num_frames))
                else:
                    raise ValueError(f"Unknown sampler: {sampler}")
                selected_files = [image_files[i] for i in indices]
            else:
                indices = list(range(total_frames))
                selected_files = image_files

            remaining = MAX_ZIP_TOTAL_BYTES
            for index, filename in zip(indices, selected_files):
                try:
                    img_bytes = read_zip_entry(zip_file, filename, remaining_bytes=remaining)
                    remaining -= len(img_bytes)
                    img = Image.open(BytesIO(img_bytes))

                    if img.format == 'GIF':
                        img.seek(img.n_frames // 2)

                    if img.mode == 'RGBA':
                        temp = Image.new('RGB', img.size, 'white')
                        temp.paste(img, (0, 0), img)
                        img = temp

                    img = img.convert('RGB')
                    frames.append(img)
                    timestamps.append(float(index))
                except ValueError:
                    raise
                except Exception as e:
                    logger.warning("Error reading ZIP frame %s: %s", filename, e)
                    continue

        if not frames:
            raise ValueError("Failed to extract any frames from ZIP")

        if resize_to_same_size and len(frames) > 1:
            target_width, target_height = frames[0].size
            for i in range(1, len(frames)):
                if frames[i].size != (target_width, target_height):
                    frames[i] = frames[i].resize(
                        (target_width, target_height),
                        Image.Resampling.LANCZOS
                    )

    except Exception as e:
        raise ValueError(f"Error extracting frames from ZIP: {e}") from e

    if return_metadata:
        return frames, dict(frame_timestamps=timestamps, source_fps=1.0,
                            duration_seconds=float(total_frames))
    return frames


def _load_frames_from_mp4(video_bytes, num_frames=16, fps=1, force_sample=False, backend='torchcodec', return_metadata=False):
    from .codec import decode_video
    return decode_video(video_bytes, num_frames, fps, force_sample, return_metadata=return_metadata)


# Aliases for backward compatibility
load_video_frames_enhanced = load_video_frames
load_video_from_zip = _load_frames_from_zip
load_video_from_mp4 = _load_frames_from_mp4
