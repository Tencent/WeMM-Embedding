"""SGLang native mono/resampling policy and maximum audio duration."""
from .processors.wemm_embedding_native.io import source_bytes
from .processors.wemm_embedding_native.media import read_audio

def load_embedding_audio(source):
    return read_audio(source_bytes(source))[:300*16000]
