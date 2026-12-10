#!/usr/bin/env bash
set -euo pipefail
wemm_model="${MODEL_PATH:?Set MODEL_PATH to the release checkpoint}"
wemm_profile="$(python -c 'import json,sys; from sglang.srt.multimodal.processors.wemm_embedding_native.embedding_profile import EmbeddingProfile; p=EmbeddingProfile.from_model(sys.argv[1]); print(p.max_tokens); print(json.dumps(dict(is_matryoshka=True,matryoshka_dimensions=p.mrl_dimensions)))' "$wemm_model")"
wemm_context="${MAX_MODEL_LEN:-${wemm_profile%%$'\n'*}}"
wemm_hf_overrides="${wemm_profile#*$'\n'}"
wemm_load_args=(--weight-loader-disable-mmap)
if [[ "$(python -c 'import json,sys; c=json.load(open(sys.argv[1]+"/config.json")); print(int(c.get("text_config",{}).get("model_type")=="qwen3_5_moe_text"))' "$wemm_model")" == 1 ]]; then
  wemm_load_args=()
fi
wemm_quant_args=()
wemm_precision_args=(--enable-tf32-matmul)
wemm_memory_fraction=0.85
if [[ "$(python -c 'import json,sys; c=json.load(open(sys.argv[1]+"/config.json")); print(int(bool(c.get("wemm_sealed_moe"))))' "$wemm_model")" == 1 ]]; then
  wemm_precision_args=()
  wemm_quant_args=(--max-total-tokens "$wemm_context")
  wemm_memory_fraction=0.95
fi
exec python -m sglang.launch_server \
  --model-path "$wemm_model" --is-embedding --json-model-override-args "$wemm_hf_overrides" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" \
  --dtype bfloat16 --context-length "$wemm_context" --tp-size "${TENSOR_PARALLEL_SIZE:-1}" \
  --mem-fraction-static "${MEM_FRACTION_STATIC:-$wemm_memory_fraction}" --max-running-requests 1 \
  --chunked-prefill-size -1 --disable-radix-cache --disable-cuda-graph \
  "${wemm_load_args[@]}" \
  "${wemm_precision_args[@]}" \
  "${wemm_quant_args[@]}" \
  --model-loader-extra-config '{"enable_multithread_load":false}' \
  --attention-backend triton --page-size 1 "$@"
