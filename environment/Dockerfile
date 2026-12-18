# Same base image and packages as the reported HF Jobs runs (Python 3.12, Debian bookworm; CUDA comes with the torch
# wheels, so the host needs only an NVIDIA driver supporting CUDA 13.0).
#   docker build -f environment/Dockerfile -t adapterdrift .
#   docker run --gpus all -e HF_TOKEN -v $PWD/results/reruns:/work/results/reruns adapterdrift python reproduce.py smoke
FROM ghcr.io/astral-sh/uv:python3.12-bookworm
ENV PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONHASHSEED=0
WORKDIR /work
COPY environment/requirements.txt environment/requirements.txt
RUN uv pip install --system -r environment/requirements.txt
COPY . /work
