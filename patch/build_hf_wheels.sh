#!/usr/bin/env bash
set -euo pipefail

patch_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
profile="${1:?Pass a Docker profile}"
output="${WEMM_WHEEL_DIR:-/opt/hf-wheels}"
case "$profile" in
  vllm-0.31.0|sglang-0.5.19) ;;
  *) echo "Unknown Docker profile: $profile" >&2; exit 2 ;;
esac
engine="${profile%-*}"
version="${profile##*-}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9;9.0}"
mkdir -p "$output"

conv=causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl
provided=/opt/hf-wheel-cache
cache="${WEMM_WHEEL_BUILD_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/wemm-hf-wheels}"
cache="$cache/$profile/$TORCH_CUDA_ARCH_LIST"
mkdir -p "$cache"

if [[ -e "$provided/$conv" && -f "$provided/$conv.arch" && "$(<"$provided/$conv.arch")" == "$TORCH_CUDA_ARCH_LIST" ]]; then
  (cd "$provided" && sha256sum --check "$conv.sha256")
  cp "$provided/$conv" "$output/"
  exit 0
fi

if [[ ! -f "$cache/$conv" ]]; then
  lock="$patch_dir/$engine/$version/requirements.lock.txt"
  python -m pip install --index-url https://pypi.org/simple uv==0.12.0
  python -m uv --no-config pip install \
    --default-index https://pypi.org/simple --index https://download.pytorch.org/whl/cu129 \
    --index-strategy unsafe-best-match --prerelease allow --constraint "$lock" \
    torch==2.13.0+cu129 einops ninja packaging psutil setuptools wheel

  export MAX_JOBS="${HF_BUILD_JOBS:-1}" NVCC_APPEND_FLAGS="--threads 1"
  IFS=';' read -ra architectures <<< "$TORCH_CUDA_ARCH_LIST"
  for arch in "${architectures[@]}"; do
    if [[ ! "$arch" =~ ^([0-9]+)\.([0-9]+)(\+PTX)?$ ]]; then
      echo "Invalid CUDA architecture: $arch" >&2
      exit 2
    fi
    sm="${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
    NVCC_APPEND_FLAGS+=" --generate-code=arch=compute_$sm,code=sm_$sm"
    if [[ "$arch" == *+PTX ]]; then
      NVCC_APPEND_FLAGS+=" --generate-code=arch=compute_$sm,code=compute_$sm"
    fi
  done
  export CAUSAL_CONV1D_FORCE_BUILD=TRUE
  stage="$(mktemp -d "$cache/.build.XXXXXX")"
  trap 'rm -rf "$stage"' EXIT
  python -m pip wheel --index-url https://pypi.org/simple --no-deps --no-build-isolation \
    --no-binary causal-conv1d --wheel-dir "$stage" \
    causal-conv1d==1.7.0
  mv "$stage/$conv" "$cache/"
fi
cp "$cache/$conv" "$output/"
printf '%s\n' "$TORCH_CUDA_ARCH_LIST" > "$output/$conv.arch"
(cd "$output" && sha256sum "$conv" > "$conv.sha256")
