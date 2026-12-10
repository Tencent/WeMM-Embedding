import os
import re

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor
from transformers.utils.versions import require_version


def load_omni_processor(model_path, max_length, max_frames=None):
    require_version("transformers==5.11.0")
    options = {"max_token_length": max_length or 32768}
    if max_frames is not None:
        options["num_frames"] = max_frames
    if not os.path.isdir(model_path):
        from huggingface_hub import snapshot_download
        model_path = snapshot_download(model_path)
    return AutoProcessor.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True, **options
    )


def process_omni_input(inputs, processor, max_length=None):
    rows = []
    for i, text in enumerate(inputs["text"]):
        video = inputs["videos"][i] if inputs.get("videos") else None
        images = inputs["images"][i] if inputs.get("images") else None
        wave = inputs["audios"][i] if inputs.get("audios") else None
        frames = [frame for frame in (video or images or []) if frame is not None]
        video_requested = "<|video_pad|>" in text or bool(video and frames)
        rows.append(_encode_row(processor, text, frames, wave, video_requested))

    if len(rows) == 1:
        return rows[0]

    length = max(row["input_ids"].size(-1) for row in rows)
    pad_id = processor.tokenizer.pad_token_id
    batch = {}
    for key, dim, value in (("input_ids", 0, pad_id), ("attention_mask", 0, 0),
                            ("position_ids", 1, 0)):
        parts = [F.pad(row[key], (0, length - row[key].size(-1)), value=value) for row in rows]
        batch[key] = torch.cat(parts, dim=dim)

    for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw",
                "audio_feature", "audio_lengths"):
        parts = [row[key] for row in rows if key in row]
        if parts:
            batch[key] = torch.cat(parts, dim=0)
    return batch


def _encode_row(processor, text, images, wave, video_requested):
    text = text.replace("<|image_pad|>", "<image>").replace("<|video_pad|>", "<video>")
    media_by_kind = {}
    if video_requested:
        if not images:
            raise ValueError("Video sample has no frames")
        if "<video>" not in text:
            text = "<video>\n" + text
        timestamps = [frame.info.get("video_time_seconds", i) for i, frame in enumerate(images)]
        media_by_kind["<video>"] = [
            dict(type="video", frames=images, frame_timestamps=timestamps, sample_fps=1.0)
        ]
    elif images:
        if "<image>" not in text:
            text = "<image>" * len(images) + "\n" + text
        media_by_kind["<image>"] = [dict(type="image", image=image) for image in images]
    if wave is not None:
        if torch.is_tensor(wave):
            waveform = wave.detach().cpu().numpy().reshape(-1)
        else:
            waveform = np.asarray(wave).reshape(-1)
        media_by_kind["<audio>"] = [dict(type="audio", array=waveform)]
        if "<audio>" not in text:
            text = "<audio>\n" + text

    # Align media entries with the placeholder order in text.
    media = []
    if media_by_kind:
        queues = {kind: list(items) for kind, items in media_by_kind.items()}
        for match in re.finditer(r"<(?:video|image|audio)>", text):
            token = match.group(0)
            if queues.get(token):
                media.append(queues[token].pop(0))
        for items in queues.values():
            media.extend(items)
    tokens = None
    while True:
        try:
            value = text if media else [{"type": "text", "text": text}]
            return processor.prepare({"conversations": [{"from": "human", "value": value}], "media": media})
        except ValueError as exc:
            overflow = re.fullmatch(r"Token Length (\d+) > MAX: (\d+)", str(exc))
            if media or overflow is None:
                raise
            tokenizer = processor.tokenizer
            if tokens is None:
                tokens = tokenizer.encode(text, add_special_tokens=False)
            excess = int(overflow[1]) - int(overflow[2])
            if excess <= 0 or len(tokens) < excess:
                raise
            tokens = tokens[:-excess]
            text = tokenizer.decode(tokens, skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)
