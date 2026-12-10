<h1 align="center">WeMM-Embedding-Omni</h1>

<p align="center">
  <a href="./README.md">English</a> | <b>中文</b>
</p>

<p align="center">
  <a href="https://tencent.github.io/WeMM-Embedding/">
    <img src="https://img.shields.io/badge/🌐-Project%20Page-07C160" alt="项目主页">
  </a>
  <a href="https://huggingface.co/collections/tencent/wemm-embedding">
    <img src="https://img.shields.io/badge/🤗-Hugging%20Face-yellow" alt="Hugging Face">
  </a>
  <a href="https://arxiv.org/abs/2612.15097">
    <img src="https://img.shields.io/badge/📄-Technical%20Report-red" alt="Technical Report">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License">
  </a>
  <a href="mmeb_v3_eval/README.md">
    <img src="https://img.shields.io/badge/MMEB--v3-Evaluation-5865F2" alt="MMEB-v3 复现">
  </a>
</p>

## 最新动态

- **2026-12-08** · 发布 **WeMM-Embedding-Omni**（0.9B、3B、5B、9B、35B-A3B），全模态向量模型系列，支持文本、图像、视觉文档、音频和视频。详见[模型库](#模型库)。
- **2026-08-25** · 发布 **WeMM-Embedding**（2B、4B、9B），视觉语言（VL）向量模型系列，支持文本、图像、视觉文档和视频。权重、推理示例、服务部署与评测结果详见 [WeMM-Embedding 文档](https://github.com/Tencent/WeMM-Embedding/blob/9c4b6ac98699c60450c4c498bd6431b2422fe3f1/README_zh.md)。

## 简介

**WeMM-Embedding-Omni** 是微信视觉团队推出的全模态向量模型系列，可将文本、图像、视觉文档、音频和视频映射到同一向量空间。基于 [WeMM-Video](https://github.com/Tencent/WeMM-Video) 构建，模型原生支持视频画面与音轨的联合编码，并可处理跨模态交错输入。全系列涵盖 0.9B 至 35B-A3B 多个规模，在各项多模态评测基准上达到领先水平，在音频与音视频理解任务上领先优势尤为显著。

<p align="center">
  <img src="assets/omni-performance.png" width="100%" alt="WeMM-Embedding-Omni 技术报告图 1：不同激活参数量的 MMEB-v3 成绩与跨基准性能对比">
</p>

图中 “In-House” 指作者内部的视觉语言和音频评测集。

## 模型库

五款模型均支持 Matryoshka 向量维度截断。35B-A3B 采用混合专家架构，每个 token 约激活 3B 参数。

| 模型 | 完整向量维度 | MMEB-v3 | MVEB（音视频） | Hugging Face |
| --- | ---: | ---: | ---: | --- |
| WeMM-Embedding-Omni-0.9B | 1024 | 58.1 | 63.2 | [模型页](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B) |
| WeMM-Embedding-Omni-3B | 2048 | 61.8 | 67.8 | [模型页](https://huggingface.co/tencent/WeMM-Embedding-Omni-3B) |
| WeMM-Embedding-Omni-5B | 2560 | 63.8 | 70.1 | [模型页](https://huggingface.co/tencent/WeMM-Embedding-Omni-5B) |
| WeMM-Embedding-Omni-9B | 4096 | 64.7 | 70.4 | [模型页](https://huggingface.co/tencent/WeMM-Embedding-Omni-9B) |
| WeMM-Embedding-Omni-35B-A3B | 2048 | 65.4 | 71.3 | [模型页](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B) |

## 快速开始

以下示例在 CUDA GPU 上直接使用 `tencent/WeMM-Embedding-Omni-3B`，可将 `model_id` 替换为模型库中的其他模型或本地目录。

```bash
pip install huggingface-hub
pip install torch torchvision torchaudio accelerate transformers==5.11.0 \
  -r "$(hf download tencent/WeMM-Embedding-Omni-3B requirements-inference.txt)"
```

五款 Omni 发布模型请使用 **`transformers==5.11.0`**。模型自带的处理器会在加载时校验这一精确版本。运行下方 Sentence Transformers 示例时，还需安装 **`sentence-transformers==5.7.0`**。以下示例已在 BF16 和 PyTorch 2.13.0（CUDA 12.9）环境下验证。

跨卡加载 35B-A3B 时，请安装与 CUDA 匹配的 `flash-linear-attention` 和 `causal-conv1d`，传入 `device_map="auto"` 并省略 `.to("cuda")`。仓库根目录的 `requirements.txt` 用于 WeMM-Embedding（VL）2B/4B/9B 模型。

[GGUF 运行代码](runtime/gguf)的构建方法、Python 推理和原生 C++ 推理示例见 [0.9B GGUF 模型卡](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B-GGUF#python-hybrid-inference)。

### Transformers

在仓库根目录运行以下代码。先做一次图文匹配：哪条描述更符合[这张剧照](assets/bunny.jpg)？后面的音频和视频示例也取自[同一段《Big Buck Bunny》短片](assets/bunny.mp4)。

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

3B 示例输出：

```text
0.560  A rabbit standing in the grass.
0.271  A train arriving at a station.
```

<details>
<summary>音频与视频</summary>

可以单独编码音轨、只编码视频画面，也可以将画面和原声编码为一个向量。

```python
audio = embed(processor(audio="assets/bunny.wav"))
frames = embed(processor(video="assets/bunny.mp4"))
video_with_sound = embed(processor(video="assets/bunny.mp4", use_audio_in_video=True))
```

如果音轨来自独立文件，可以同时传入视频和音频路径。

```python
video_with_external_audio = embed(processor(video="assets/bunny.mp4", audio="assets/bunny.wav"))
```

</details>

<details>
<summary>组合文本、图像和音频</summary>

图像和描述可以直接一起传入。这里指定输出为 256 维。

```python
captioned_image = embed(processor(image="assets/bunny.jpg", text="A rabbit in the grass."), dimension=256)
```

如果需要在文字中穿插图像和音频，按阅读顺序写占位符，再按相同顺序列出文件。整个场景输出一个向量。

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

可以直接通过 Hugging Face 模型 ID（或本地模型目录）加载。示例按输入顺序为文本和图片各返回一个 256 维向量。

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

## 服务部署

### 选择后端

| 后端 | 示例格式 | 请求接口 |
| --- | --- | --- |
| Transformers | BF16 | `POST /embed` |
| vLLM 0.31.0（Omni 补丁） | BF16 | `POST /v1/embeddings` |
| SGLang 0.5.19（Omni 补丁） | BF16 | `POST /encode` |

### Transformers HTTP

在仓库根目录启动示例服务（默认加载 `tencent/WeMM-Embedding-Omni-3B`，也可通过 `MODEL` 指定其他模型 ID 或本地路径），响应中的 `embedding` 字段即为向量。

```bash
pip install fastapi uvicorn python-multipart
uvicorn examples.omni_server:create_app --factory --host 127.0.0.1 --port 8000
```

```bash
curl -s http://127.0.0.1:8000/embed -F 'text=A rabbit in the grass.' -F dimensions=256
curl -s http://127.0.0.1:8000/embed -F video=@assets/bunny.mp4 -F use_audio_in_video=true
```

### 使用 Docker 部署原生后端

Docker 使用 `serving/vllm.sh` 和 `serving/sglang.sh` 启动 Omni 模型。仓库中的 `scripts/serve_*.sh` 用于上一代 WeMM-Embedding 视觉语言模型。

安装 Docker Compose 和 NVIDIA Container Toolkit，先将 BF16 模型下载到本地（默认 `./WeMM-Embedding-Omni-3B`，也可通过 `MODEL` 指定其他本地目录），再在仓库根目录选择后端构建并启动服务，通过 `127.0.0.1:8000` 提供向量接口。

```bash
hf download tencent/WeMM-Embedding-Omni-3B --local-dir ./WeMM-Embedding-Omni-3B
```

原生后端默认单并发，以对齐参考向量。媒体从客户端上传，每项上限 100 MiB。对外提供服务前，请配置鉴权、请求体大小限制和网络隔离。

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

35B-A3B 启动前设置 `export TENSOR_PARALLEL_SIZE=2`。非 Docker 环境的安装步骤见[原生补丁说明](patch/README.md)。

#### 发送请求

另开终端，按已启动的后端选择命令。客户端输出 JSON 格式的向量。仅编码视频画面时省略 `--use-audio-in-video`。

```bash
python examples/omni_client.py vllm --text "A rabbit in the grass." --dimensions 256
python examples/omni_client.py vllm --video assets/bunny.mp4 --use-audio-in-video
```

```bash
python examples/omni_client.py sglang --text "A rabbit in the grass." --dimensions 256
python examples/omni_client.py sglang --video assets/bunny.mp4 --use-audio-in-video
```

## MMEB-v3 评测

[Omni 技术报告](https://arxiv.org/abs/2612.15097)表 3 使用单向量表示，总分为 190 个任务的等权平均。图像类包含 MCMR，18 个视频任务仅使用画面帧。模型库中的 MVEB 成绩对应音视频联合输入。

| 模型 | 总分 | 图像（37） | 视频（18） | 视觉文档（24） | 音频（11） | 文本（53） | Agent（47） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9B | 58.1 | 73.0 | 66.5 | 78.5 | 49.9 | 45.6 | 48.8 |
| 3B | 61.8 | 78.2 | 70.8 | 80.8 | 54.3 | 49.2 | 51.7 |
| 5B | 63.8 | 79.4 | 72.8 | 82.2 | 56.6 | 52.5 | 52.9 |
| 9B | 64.7 | 81.1 | 74.5 | 82.9 | 57.0 | 52.9 | 54.1 |
| 35B-A3B | 65.4 | 80.8 | 75.1 | 82.7 | 54.1 | 54.8 | 55.2 |

数据下载以及单机、多机评测命令见 [MMEB-v3 复现说明](mmeb_v3_eval/README.md)。

## 技术报告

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

**WeMM-Embedding（VL）** · [arXiv](https://arxiv.org/abs/2608.24053)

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

## 许可证

除非另有说明，本仓库中由腾讯撰写的代码以 [Apache License 2.0](LICENSE) 发布。

第三方组件及样例素材的授权见[第三方声明](THIRD_PARTY_NOTICES.md)和[素材署名](assets/README.md)。
