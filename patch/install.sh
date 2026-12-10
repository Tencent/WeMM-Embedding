#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
engine="${1:?Pass the engine and version}"
version="${2:?Pass the engine and version}"
case "$engine-$version" in
  vllm-0.31.0|sglang-0.5.19) ;;
  *) echo "Unsupported backend: $engine $version" >&2; exit 2 ;;
esac
python -c 'import sys; assert sys.version_info[:2] == (3, 12) and sys.prefix != sys.base_prefix, "Activate a Python 3.12 virtual environment"'
python -m pip install uv==0.12.0
wheels="${WEMM_WHEEL_DIR:-$VIRTUAL_ENV/wemm-wheels}"
if ! compgen -G "$wheels/causal_conv1d-*.whl" >/dev/null; then
  WEMM_WHEEL_DIR="$wheels" WEMM_WHEEL_BUILD_CACHE="${WEMM_WHEEL_BUILD_CACHE:-$VIRTUAL_ENV/wemm-wheel-build}" \
    bash "$root/build_hf_wheels.sh" "$engine-$version"
fi
python -m uv --no-config pip sync --python "$(command -v python)" \
  --default-index https://pypi.org/simple --index https://download.pytorch.org/whl/cu129 \
  --index-strategy unsafe-best-match --find-links "$wheels" "$root/$engine/$version/requirements.lock.txt"
python "$root/apply.py" "$engine" "$version"
