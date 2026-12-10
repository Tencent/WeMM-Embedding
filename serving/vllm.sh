#!/usr/bin/env bash
set -euo pipefail
wemm_model="${MODEL_PATH:?Set MODEL_PATH to the release checkpoint}"
wemm_profile="$(python -c 'import json,sys; from vllm.multimodal.processing.wemm_embedding.embedding_profile import EmbeddingProfile; p=EmbeddingProfile.from_model(sys.argv[1]); print(p.max_tokens); print(json.dumps(dict(is_matryoshka=True,matryoshka_dimensions=p.mrl_dimensions,pooling_type="LAST")))' "$wemm_model")"
wemm_context="${MAX_MODEL_LEN:-${wemm_profile%%$'\n'*}}"
wemm_hf_overrides="${wemm_profile#*$'\n'}"
wemm_kv_bytes="${KV_CACHE_MEMORY_BYTES:-$(python -c 'import json,sys; c=json.load(open(sys.argv[1]+"/config.json")); t=c.get("text_config",{}); print((1 if t.get("model_type")=="qwen3_5_moe_text" or t.get("hidden_size",4096)<=1024 else 6)*1024**3)' "$wemm_model")}"
wemm_load_strategy="${SAFETENSORS_LOAD_STRATEGY:-$(python -c 'import json,sys; c=json.load(open(sys.argv[1]+"/config.json")); print("lazy" if c.get("text_config",{}).get("model_type")=="qwen3_5_moe_text" else "eager")' "$wemm_model")}"
exec python -m vllm.entrypoints.openai.api_server \
  --model "$wemm_model" --served-model-name wemm-embedding-omni \
  --runner pooling --hf-overrides "$wemm_hf_overrides" --dtype bfloat16 \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" \
  --max-model-len "$wemm_context" --max-num-seqs 1 --max-num-batched-tokens "$wemm_context" \
  --gpu-memory-utilization 0.85 --kv-cache-memory-bytes "$wemm_kv_bytes" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-1}" \
  --enforce-eager --no-enable-prefix-caching --no-enable-chunked-prefill \
  --mm-processor-cache-gb 0 --skip-mm-profiling \
  --safetensors-load-strategy "$wemm_load_strategy" \
  --pooler-config '{"pooling_type":"LAST","use_activation":true}' \
  --attention-config '{"backend":"FLASH_ATTN","flash_attn_version":2}' \
  --mm-encoder-attn-backend FLASH_ATTN \
  --limit-mm-per-prompt '{"image":1,"video":1,"audio":1}' "$@"
