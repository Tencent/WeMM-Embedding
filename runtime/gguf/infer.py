"""Embed original text and media with the llama.cpp GGUF backbone."""
import argparse
import json
from pathlib import Path


def add_runtime_args(parser):
    parser.add_argument('--runner', type=Path, required=True)
    parser.add_argument('--device', default='cpu', help='PyTorch media frontend device')
    parser.add_argument('--gpu-layers', type=int, default=0, help='llama.cpp layers to offload')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--context', type=int)
    parser.add_argument('--batch', type=int, default=512, help='Prefill chunk size for a single input')
    parser.add_argument('--timeout', type=int, default=900, help='Seconds to wait for worker startup or one request')


def runtime_options(args):
    return {key: getattr(args, key) for key in ('device', 'gpu_layers', 'threads', 'context', 'batch', 'timeout')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--format', help='Language GGUF tier selected from a combined bundle')
    parser.add_argument('--text', default='')
    parser.add_argument('--instruction')
    for kind in ('image', 'audio', 'video'):
        parser.add_argument('--' + kind)
    parser.add_argument('--use-audio-in-video', action='store_true')
    parser.add_argument('--dim', type=int)
    parser.add_argument('--output', type=Path)
    add_runtime_args(parser)
    args = parser.parse_args()

    import torch
    from .runtime import GGUFEmbedder

    torch.set_num_threads(args.threads)
    with GGUFEmbedder(args.model, args.runner, weight_format=args.format, **runtime_options(args)) as model:
        vector = model.encode(args.text, image=args.image, audio=args.audio, video=args.video,
                              instruction=args.instruction, use_audio_in_video=args.use_audio_in_video,
                              dim=args.dim)
    report = {'backend': 'gguf', 'shape': list(vector.shape), 'norm': vector.norm(dim=-1).tolist()}
    if args.output:
        with args.output.open('x') as stream:
            json.dump(report | {'embedding': vector.tolist()}, stream)
            stream.write('\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
