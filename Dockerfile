FROM docker.io/nvidia/cuda:12.9.1-cudnn-devel-ubuntu24.04@sha256:1cb02388491c05441f8963d42bc38b6ec5462fba95a8e3bb2cb8e6091f0738c8 AS base
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get -o Acquire::Retries=3 update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates ffmpeg git libgl1 libglib2.0-0t64 libnuma1 patch \
    libsndfile1 ninja-build python3 python3-dev python3-venv && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH VIRTUAL_ENV=/opt/venv UV_LINK_MODE=copy
WORKDIR /opt/wemm

FROM base AS kernels
ARG ENGINE=vllm
ARG VERSION=0.31.0
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
COPY patch/build_hf_wheels.sh patch/
COPY patch/wheels/ /opt/hf-wheel-cache/
COPY patch/${ENGINE}/${VERSION}/requirements.lock.txt patch/${ENGINE}/${VERSION}/
RUN bash patch/build_hf_wheels.sh "$ENGINE-$VERSION"

FROM base
ARG ENGINE=vllm
ARG VERSION=0.31.0
COPY --from=kernels /opt/hf-wheels /opt/hf-wheels
COPY LICENSE THIRD_PARTY_NOTICES.md ./
COPY licenses/ licenses/
COPY patch/common/ patch/common/
COPY patch/apply.py patch/install.sh patch/
COPY patch/${ENGINE}/${VERSION}/ patch/${ENGINE}/${VERSION}/
RUN WEMM_WHEEL_DIR=/opt/hf-wheels bash patch/install.sh "$ENGINE" "$VERSION" \
    && python -c 'from torchcodec.decoders import AudioDecoder, VideoDecoder' \
    && rm -rf /opt/hf-wheels /root/.cache
COPY serving/${ENGINE}.sh /opt/wemm/serve.sh
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video HF_HUB_OFFLINE=1
ENTRYPOINT ["/bin/bash", "/opt/wemm/serve.sh"]
