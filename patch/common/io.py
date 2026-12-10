"""Decode media uploaded with an embedding request."""
import base64

MAX_MEDIA_BYTES = 100 * 1024**2
MAX_ZIP_ENTRY_BYTES = 32 * 1024**2
MAX_ZIP_TOTAL_BYTES = 256 * 1024**2


def read_zip_entry(archive, name, *, max_entry_bytes=MAX_ZIP_ENTRY_BYTES, remaining_bytes=MAX_ZIP_TOTAL_BYTES):
    info = archive.getinfo(name)
    limit = min(max_entry_bytes, remaining_bytes)
    if limit < 0 or info.file_size > limit:
        raise ValueError("Decompressed ZIP media exceeds size limit")
    with archive.open(info, "r") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Decompressed ZIP media exceeds size limit")
    return data


def source_bytes(value):
    if isinstance(value, dict):
        value = value.get("url")
    if isinstance(value, bytes):
        if len(value) > MAX_MEDIA_BYTES:
            raise ValueError("Media exceeds the 100 MiB limit")
        return value
    if not isinstance(value, str) or not value.startswith("data:"):
        raise ValueError("Upload media as a base64 data URL")
    comma = value.find(",", 0, 256)
    if comma < 0 or not value[:comma].endswith(";base64"):
        raise ValueError("Expected a base64 data URL")
    if len(value) - comma - 1 > 4 * ((MAX_MEDIA_BYTES + 2) // 3):
        raise ValueError("Media exceeds the 100 MiB limit")
    return source_bytes(base64.b64decode(value[comma + 1:], validate=True))
