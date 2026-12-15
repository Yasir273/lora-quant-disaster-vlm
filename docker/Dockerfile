# GPU environment for the quant/ experiments (Moondream2 fp16 vs int8).
#
# Same libraries as the pinned Colab setup in quant/README.md, with one change:
# torch 2.6.0 (cu124) has no kernels for Blackwell GPUs (sm_120, e.g. RTX PRO
# 1000 Blackwell / RTX 50xx), so this image uses torch 2.7.0 built for CUDA 12.8.
# transformers / peft / bitsandbytes stay at the pinned versions.
#
# The project folder is mounted at /work at run time, so results are written
# straight back to the host. See docker/README.md.
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/hf_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3-pip libgl1 libglib2.0-0 git \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python

RUN pip install --retries 10 --timeout 120 torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
RUN pip install transformers==4.36.2 peft==0.7.1 bitsandbytes==0.45.5 accelerate==1.6.0 \
        einops opencv-python-headless nltk "numpy<2"

# bitsandbytes imports triton, which compiles a small CUDA helper at first use
# and needs a C compiler and the Python headers for that.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Compatibility shim: peft 0.7.1 reads MatmulLtState.memory_efficient_backward
# when it wraps 8-bit layers with LoRA, but bitsandbytes 0.45 no longer sets it
# ("'MatmulLtState' object has no attribute 'memory_efficient_backward'").
# The flag only affects training backward passes; False is the old default.
# Newer peft needs newer transformers, and older bitsandbytes needs triton.ops
# (gone in torch 2.7), so pinning around it is not possible here.
RUN printf '\n# docker/Dockerfile shim for peft 0.7.1\nMatmulLtState.memory_efficient_backward = False\n' \
        >> /usr/local/lib/python3.10/dist-packages/bitsandbytes/autograd/_functions.py

# For executing notebooks/quantization_results.ipynb inside the container
RUN pip install nbconvert nbclient ipykernel pandas matplotlib
# JupyterLab for the live class demo (notebooks/live_demo.ipynb)
RUN pip install jupyterlab "ipykernel<7"

WORKDIR /work
