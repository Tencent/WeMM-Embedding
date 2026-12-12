<h1 align="center">WeMM-Embedding-Omni</h1>

<p align="center">
  <b>English</b> | <a href="./README_zh.md">中文</a>
</p>

<p align="center">
  <a href="https://huggingface.co/collections/tencent/wemm-embedding">
    <img src="https://img.shields.io/badge/🤗-Hugging%20Face-yellow" alt="Hugging Face">
    <a href="https://www.modelscope.cn/collections/WeChat-Vision/WeMM-Embedding">
    <img src="https://img.shields.io/badge/🤖-ModelScope-624AFF" alt="ModelScope">
  </a>
  <a href="https://arxiv.org/abs/2612.15097">
    <img src="https://img.shields.io/badge/📄-Technical%20Report-red" alt="Technical Report">
  </a>
  <a href="https://tencent.github.io/WeMM-Embedding/">
    <img src="https://img.shields.io/badge/🌐-Project%20Page-07C160" alt="Project Page">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License">
  </a>
  <a href="mmeb_v3_eval/README.md">
    <img src="https://img.shields.io/badge/MMEB--v3-Evaluation-5865F2" alt="MMEB-v3 evaluation">
  </a>
</p>

## News

- **2026-12-08** · Released **WeMM-Embedding-Omni** (0.9B, 3B, 5B, 9B, and 35B-A3B), our omnimodal embedding family supporting text, images, visual documents, audio, and video. See the [Model Zoo](#model-zoo).
- **2026-08-25** · Released **WeMM-Embedding** (2B, 4B, and 9B), our vision-language (VL) embedding family supporting text, images, visual documents, and video. See the [WeMM-Embedding documentation](https://github.com/Tencent/WeMM-Embedding/blob/9c4b6ac98699c60450c4c498bd6431b2422fe3f1/README.md) for checkpoints, inference examples, serving, and benchmark results.

## Overview

**WeMM-Embedding-Omni** is an omnimodal embedding model family from WeChat Vision that maps text, images, visual documents, audio, and video into a shared vector space. Built on [WeMM-Video](https://github.com/Tencent/WeMM-Video), it natively encodes videos together with their soundtracks and accepts interleaved inputs across modalities. Spanning 0.9B to 35B-A3B, the family achieves state-of-the-art performance across multimodal benchmarks, with particularly strong leads in audio and audio-visual video understanding.

<p align="center">
  <img src="assets/omni-performance.png" width="100%" alt="Figure 1 from the WeMM-Embedding-Omni technical report: MMEB-v3 scores by activated parameters and performance across benchmarks">
</p>

## Model Zoo

All five models support Matryoshka embeddings. The 35B-A3B mixture-of-experts model activates about 3B parameters per token.

| Model | Full dimension | MMEB-v3 | MVEB (video with audio) | Hugging Face |
| --- | ---: | ---: | ---: | --- |
| WeMM-Embedding-Omni-0.9B | 1024 | 58.1 | 63.2 | [Model card](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B) |
| WeMM-Embedding-Omni-3B | 2048 | 61.8 | 67.8 | [Model card](https://huggingface.co/tencent/WeMM-Embedding-Omni-3B) |
| WeMM-Embedding-Omni-5B | 2560 | 63.8 | 70.1 | [Model card](https://huggingface.co/tencent/WeMM-Embedding-Omni-5B) |
| WeMM-Embedding-Omni-9B | 4096 | 64.7 | 70.4 | [Model card](https://huggingface.co/tencent/WeMM-Embedding-Omni-9B) |
| WeMM-Embedding-Omni-35B-A3B | 2048 | 65.4 | 71.3 | [Model card](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B) |

## Quick start

The following examples use `tencent/WeMM-Embedding-Omni-3B` on a CUDA GPU. Replace `model_id` with any checkpoint from the Model Zoo (or a local directory).

```bash
pip install huggingface-hub
pip install torch torchvision torchaudio accelerate transformers==5.11.0 \
  -r "$(hf download tencent/WeMM-Embedding-Omni-3B requirements-inference.txt)"
```

Use **`transformers==5.11.0`** for all five released Omni checkpoints. Their processor checks this exact version at load time. For the Sentence Transformers example, also install **`sentence-transformers==5.7.0`**. The examples were verified in BF16 with PyTorch 2.13.0 (CUDA 12.9).

For 35B-A3B across GPUs, install CUDA-compatible `flash-linear-attention` and `causal-conv1d`, pass `device_map="auto"` and omit `.to("cuda")`. The root `requirements.txt` is for the WeMM-Embedding (VL) 2B/4B/9B models.

For the [GGUF runtime](runtime/gguf), see the [0.9B GGUF model card](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B-GGUF#python-hybrid-inference) for build instructions and examples using the Python and native C++ runners.

### Transformers

Run the snippets from the repository root. Start with an image search: which caption better matches the [film still](assets/bunny.jpg)? The image, audio and video examples all come from the same [Big Buck Bunny clip](assets/bunny.mp4).

```python
import torch
from torch.nn.functional import cosine_similarity
from transformers import AutoModel, AutoProcessor

model_id = "tencent/WeMM-Embedding-Omni-3B"
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModel.from_pretrained(
    model_id, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa"
).eval().to("cuda")


@torch.inference_mode()
def embed(inputs, dimension=None):
    inputs = {name: tensor.to(model.device) for name, tensor in inputs.items()}
    return model(**inputs, dimension=dimension).embeddings.float()


picture = embed(processor(image="assets/bunny.jpg"))
for caption in ["A rabbit standing in the grass.", "A train arriving at a station."]:
    text = embed(processor(text=caption))
    print(f"{cosine_similarity(picture, text).item():.3f}  {caption}")
```

3B example output:

```text
0.560  A rabbit standing in the grass.
0.271  A train arriving at a station.
```

<details>
<summary>Audio and video</summary>

Encode the soundtrack, the silent frames, or both together. Each call returns one embedding.

```python
audio = embed(processor(audio="assets/bunny.wav"))
frames = embed(processor(video="assets/bunny.mp4"))
video_with_sound = embed(processor(video="assets/bunny.mp4", use_audio_in_video=True))
```

To supply a separate audio track, pass both files explicitly.

```python
video_with_external_audio = embed(processor(video="assets/bunny.mp4", audio="assets/bunny.wav"))
```

</details>

<details>
<summary>Combining text, an image and audio</summary>

For an image and a caption, pass both to the processor. Here the output has 256 dimensions.

```python
captioned_image = embed(processor(image="assets/bunny.jpg", text="A rabbit in the grass."), dimension=256)
```

For interleaved input, place the media markers in reading order and list the files in the same order. This produces one embedding for the entire scene.

```python
scene = {
    "conversations": [{"from": "human", "value": "Scene: <image> Soundtrack: <audio>"}],
    "media": [
        {"type": "image", "path": "bunny.jpg"},
        {"type": "audio", "path": "bunny.wav"},
    ],
}
scene_embedding = embed(processor.prepare(scene, media_root="assets"))
```

</details>

### Sentence Transformers

Load the model directly by Hugging Face model ID (or a local checkpoint directory). The example returns a 256-dimensional embedding for each input, in input order.

```bash
pip install sentence-transformers==5.7.0 transformers==5.11.0
```

```python
from sentence_transformers import SentenceTransformer

model_id = "tencent/WeMM-Embedding-Omni-3B"
model = SentenceTransformer(model_id, trust_remote_code=True)
samples = ["A rabbit standing in the grass.", {"image": "assets/bunny.jpg"}]
vectors = model.encode(samples, dimension=256)
print(vectors.shape)  # (2, 256)
```

## Serving

### Choose a runtime

| Runtime | Example checkpoint format | Endpoint |
| --- | --- | --- |
| Transformers | BF16 | `POST /embed` |
| vLLM 0.31.0 with the Omni patch | BF16 | `POST /v1/embeddings` |
| SGLang 0.5.19 with the Omni patch | BF16 | `POST /encode` |

### Transformers HTTP

From the repository root, start the example service (defaults to `tencent/WeMM-Embedding-Omni-3B`; set `MODEL` to use another model ID or local path). The response has an `embedding` field.

```bash
pip install fastapi uvicorn python-multipart
uvicorn examples.omni_server:create_app --factory --host 127.0.0.1 --port 8000
```

```bash
curl -s http://127.0.0.1:8000/embed -F 'text=A rabbit in the grass.' -F dimensions=256
curl -s http://127.0.0.1:8000/embed -F video=@assets/bunny.mp4 -F use_audio_in_video=true
```

### Native serving with Docker

Docker uses `serving/vllm.sh` and `serving/sglang.sh` for Omni checkpoints. The `scripts/serve_*.sh` launchers target the earlier WeMM-Embedding vision-language models.

Use Docker Compose with the NVIDIA Container Toolkit. Download a BF16 checkpoint locally (default `./WeMM-Embedding-Omni-3B`, or set `MODEL` to another local path), then build and start one backend from the repository root. The service listens on `127.0.0.1:8000`.

```bash
hf download tencent/WeMM-Embedding-Omni-3B --local-dir ./WeMM-Embedding-Omni-3B
```

The native defaults use one request at a time for numerical parity. Upload media from the client (100 MiB per item). Before exposing a service beyond loopback, add authentication, a request-body limit and network isolation.

**vLLM 0.31.0**

```bash
docker compose build vllm-031
docker compose up vllm-031
```

**SGLang 0.5.19**

```bash
docker compose build sglang-0519
docker compose up sglang-0519
```

For 35B-A3B, export `TENSOR_PARALLEL_SIZE=2` before starting the service. See the [patch guide](patch/README.md) for installation without Docker.

#### Send a request

From a second terminal, select the running backend. The client returns the embedding as a JSON array. To use only video frames, omit `--use-audio-in-video`.

```bash
python examples/omni_client.py vllm --text "A rabbit in the grass." --dimensions 256
python examples/omni_client.py vllm --video assets/bunny.mp4 --use-audio-in-video
```

```bash
python examples/omni_client.py sglang --text "A rabbit in the grass." --dimensions 256
python examples/omni_client.py sglang --video assets/bunny.mp4 --use-audio-in-video
```

## MMEB-v3 evaluation

Table 3 of the [Omni technical report](https://arxiv.org/abs/2612.15097) uses one vector per input. The overall score is the mean across all 190 tasks. Image includes MCMR. The 18 video tasks use visual frames only. MVEB in the Model Zoo evaluates video with audio.

| Model | Overall | Image (37) | Video (18) | VisDoc (24) | Audio (11) | Text (53) | Agent (47) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9B | 58.1 | 73.0 | 66.5 | 78.5 | 49.9 | 45.6 | 48.8 |
| 3B | 61.8 | 78.2 | 70.8 | 80.8 | 54.3 | 49.2 | 51.7 |
| 5B | 63.8 | 79.4 | 72.8 | 82.2 | 56.6 | 52.5 | 52.9 |
| 9B | 64.7 | 81.1 | 74.5 | 82.9 | 57.0 | 52.9 | 54.1 |
| 35B-A3B | 65.4 | 80.8 | 75.1 | 82.7 | 54.1 | 54.8 | 55.2 |

For the dataset download and single-node or multi-node evaluation commands, see the [MMEB-v3 guide](mmeb_v3_eval/README.md).

## Technical reports

**WeMM-Embedding-Omni** · [arXiv](https://arxiv.org/abs/2612.15097)

```bibtex
@article{wemm-embedding-omni,
  title = {WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales},
  author = {Junjie Zhou and Ke Mei and Lei Li and Tianyi Wang and Qijie Wei and Guanyou He and Jinjing Huang and Chen Ling and Rihong Qiu and Feng Lin and Fengyun Rao and Jing Lyu},
  year = {2026},
  eprint = {2612.15097},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.15097}
}
```

**WeMM-Embedding (VL)** · [arXiv](https://arxiv.org/abs/2608.24053)

```bibtex
@article{wemm-embedding,
  title = {WeMM-Embedding: WeChat Multi-Modal Embedding Technical Report},
  author = {Junjie Zhou and Ke Mei and Lei Li and Tianyi Wang and Fengyun Rao and Jing Lyu},
  year = {2026},
  eprint = {2608.24053},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2608.24053}
}
```

## License

Unless otherwise noted, Tencent-authored code in this repository is released under the
[Apache License 2.0](LICENSE).

See the [third-party notices](THIRD_PARTY_NOTICES.md) and [sample media credits](assets/README.md).
