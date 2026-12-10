# Native embedding runtimes

The version-specific patches target the following releases on Linux x86-64. Both profiles use CUDA 12.9, Python 3.12 and Transformers 5.11.0.

| Compose service | Framework | PyTorch |
| --- | --- | --- |
| `vllm-031` | vLLM 0.31.0 | 2.13.0 |
| `sglang-0519` | SGLang 0.5.19 | 2.13.0 |

For Docker, run `docker compose build SERVICE` and `docker compose up SERVICE` from the repository root. Set `MODEL` to the absolute path of a downloaded BF16 checkpoint. For 35B-A3B use `vllm-031` or `sglang-0519` and set `TENSOR_PARALLEL_SIZE=2`. Building the CUDA extensions requires disk space for the toolkit and build dependencies.

To reuse a CUDA 12.9 wheel across builds, run `WEMM_WHEEL_DIR="$PWD/patch/wheels" bash patch/build_hf_wheels.sh vllm-0.31.0` in a Python 3.12 build environment. Docker verifies the wheel against its accompanying `.sha256` and `.arch` files before reusing it.

## Install outside Docker

Install the CUDA 12.9 toolkit, a C++ compiler, GNU patch, Ninja, Git, FFmpeg and libsndfile. Both profiles compile causal-conv1d. Start each backend in its own Python environment.

```bash
python3.12 -m venv .venv-vllm
source .venv-vllm/bin/activate
bash patch/install.sh vllm 0.31.0
MODEL_PATH="$MODEL" PORT=8000 bash serving/vllm.sh
```

For SGLang, run `bash patch/install.sh sglang 0.5.19` and `MODEL_PATH="$MODEL" PORT=8000 bash serving/sglang.sh` in its own environment.

To apply only the source overlay to an existing matching installation, run the dry run followed by the install. Each command checks file hashes before writing.

```bash
python patch/apply.py vllm 0.31.0 --dry-run
python patch/apply.py vllm 0.31.0
```

To patch a clean checkout at the corresponding upstream tag, add `--target /path/to/checkout` to both commands.

The installer verifies the upstream and patched SHA-256 digests. The `patches/` directories contain unified diffs against the tagged upstream files. New modules are in `overlay/`, with identical modules shared in `patch/common/`.

Both launchers bind to `127.0.0.1:8000` by default. Upload media as base64 data URLs (100 MiB per item). Put authentication, request-body limits and network isolation in front of a public endpoint. Native serving accepts one image, one audio clip, or a video with optional audio. Use Transformers for interleaved multi-image inputs.

The default BF16 settings prioritize numerical parity at concurrency one. For a dense checkpoint you can test concurrency with `MODEL_PATH="$MODEL" bash serving/vllm.sh --max-num-seqs 2` or `MODEL_PATH="$MODEL" bash serving/sglang.sh --max-running-requests 2`. The 35B-A3B reference implementation requires one sequence.

The CUDA wheel build exports `TORCH_CUDA_ARCH_LIST` (default `8.0;8.6;8.9;9.0`). Override it in the environment for a source install, or pass `--build-arg TORCH_CUDA_ARCH_LIST=9.0` to `docker compose build`. Extension support also depends on the CUDA toolkit and upstream kernel implementation. The lock files retain transitive framework requirements, including prereleases pinned by SGLang.
