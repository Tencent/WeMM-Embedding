import argparse
import base64
import json
import mimetypes
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("vllm", "sglang"))
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--text")
    for kind in ("image", "audio", "video"):
        parser.add_argument(f"--{kind}", type=Path)
    parser.add_argument("--use-audio-in-video", action="store_true")
    parser.add_argument("--dimensions", type=int)
    args = parser.parse_args()
    if not any((args.text, args.image, args.audio, args.video)):
        parser.error("Supply --text, --image, --audio or --video.")
    if args.use_audio_in_video and (not args.video or args.audio):
        parser.error("--use-audio-in-video requires a video without a separate audio file.")
    if args.image and (args.video or args.audio):
        parser.error("Supply a single image, audio, video, or video with audio.")
    if args.dimensions is not None and args.dimensions < 1:
        parser.error("--dimensions must be positive.")
    parsed_url = urlparse(args.url)
    if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
        parser.error("--url must be an http:// or https:// URL.")
    content = []
    body = {"text": args.text or ""}
    for kind in ("image", "video", "audio"):
        path = getattr(args, kind)
        if path is None:
            continue
        if not path.is_file() or path.stat().st_size > 100 * 1024**2:
            parser.error(f"Expected a media file of at most 100 MiB: {path}")
        mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
        uri = f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        media = {"url": uri}
        if kind == "video" and args.use_audio_in_video:
            media["use_audio"] = True
        content.append({"type": kind + "_url", kind + "_url": media})
        body[kind + "_data"] = media if kind == "video" else uri

    if args.backend == "vllm":
        endpoint = "/v1/embeddings"
        if args.video and args.audio:
            content[0]["video_url"]["audio"] = content.pop()["audio_url"]["url"]
        if args.text:
            content.append({"type": "text", "text": args.text})
        body = {"model": "wemm-embedding-omni", "messages": [{"role": "user", "content": content}]}
    else:
        endpoint = "/encode"
    if args.dimensions is not None:
        body["dimensions"] = args.dimensions
    request = Request(args.url.rstrip("/") + endpoint, data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        result = json.load(response)
    vector = result["data"][0]["embedding"] if args.backend == "vllm" else result["embedding"]
    print(json.dumps(vector))


if __name__ == "__main__":
    main()
