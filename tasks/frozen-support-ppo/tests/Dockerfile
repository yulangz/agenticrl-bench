FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime@sha256:7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN python -m pip install --no-cache-dir transformers==5.3.0 huggingface-hub==1.5.0
RUN HF_HUB_DISABLE_XET=1 python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca", allow_patterns=["*.json", "*.safetensors", "merges.txt", "LICENSE"], local_dir="/opt/qwen")' \
    && echo 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b  /opt/qwen/model.safetensors' | sha256sum -c - \
    && rm -rf /opt/qwen/.cache
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN useradd --create-home --shell /bin/bash verifier-candidate
COPY trusted/ /opt/frozen-verifier/
COPY test.sh check.py check_report.py /tests/
WORKDIR /opt/frozen-verifier
