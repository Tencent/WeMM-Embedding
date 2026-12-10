# SPDX-License-Identifier: Apache-2.0
"""SGLang video sampling profile for WeMM-Embedding-Omni."""
from .processors.wemm_embedding_native.io import source_bytes
from .processors.wemm_embedding_native.media import read_video


def load_embedding_video(source):
    data = source_bytes(source)
    return read_video(data, "zip" if data[:4] == b"PK\x03\x04" else "mp4", frames=64)
