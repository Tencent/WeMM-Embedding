#!/usr/bin/env bash
set -euo pipefail
wemm_model="${MODEL_PATH:?Set MODEL_PATH to the release checkpoint}"
wemm_profile="$(python - "$wemm_model" "${MAX_MODEL_LEN:-}" <<'PY'
import json
from pathlib import Path
import sys

from sglang.srt.multimodal.processors.wemm_embedding_native.embedding_profile import EmbeddingProfile

config = json.loads((Path(sys.argv[1]) / "config.json").read_text())
profile = EmbeddingProfile.from_config(config)
context = int(sys.argv[2] or profile.max_tokens)
moe = config["text_config"]["model_type"] == "qwen3_5_moe_text"
sealed = bool(config.get("wemm_sealed_moe"))
if (sealed and not config.get("quantization_config") and not config.get("wemm_embedding_quantization")
        and context == config.get("embedding_inference", {}).get("max_tokens")):
    # SGLang reserves six slots and requires input length below the remaining capacity.
    context += 7
print(context, int(moe), int(sealed))
print(json.dumps(dict(is_matryoshka=True, matryoshka_dimensions=profile.mrl_dimensions)))
PY
)"
read -r wemm_context wemm_moe wemm_sealed <<< "$wemm_profile"
wemm_hf_overrides="${wemm_profile#*$'\n'}"
wemm_args=()
if [[ "$wemm_moe" != 1 ]]; then
  wemm_args+=(--weight-loader-disable-mmap)
fi
if [[ "$wemm_sealed" == 1 ]]; then
  wemm_args+=(--max-total-tokens "$wemm_context")
  wemm_memory_fraction=0.95
else
  wemm_args+=(--enable-tf32-matmul)
  wemm_memory_fraction=0.85
fi
exec python -m sglang.launch_server \
  --model-path "$wemm_model" --is-embedding --json-model-override-args "$wemm_hf_overrides" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" \
  --dtype bfloat16 --context-length "$wemm_context" --tp-size "${TENSOR_PARALLEL_SIZE:-1}" \
  --mem-fraction-static "${MEM_FRACTION_STATIC:-$wemm_memory_fraction}" --max-running-requests 1 \
  --chunked-prefill-size -1 --disable-radix-cache --disable-cuda-graph \
  "${wemm_args[@]}" \
  --model-loader-extra-config '{"enable_multithread_load":false}' \
  --attention-backend triton --page-size 1 "$@"
