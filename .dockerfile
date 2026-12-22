FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,video,utility

# Cài đặt Python, ca-certificates và công cụ giải nén tối thiểu
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    curl \
    xz-utils \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Tải static FFmpeg bản GPL mới nhất đã tối ưu sẵn CUDA + NVENC + scale_cuda + HLS
RUN curl -L -o /tmp/ffmpeg.tar.xz \
    https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz \
    && tar -xf /tmp/ffmpeg.tar.xz -C /tmp \
    && mv /tmp/ffmpeg-*/bin/ffmpeg /usr/local/bin/ffmpeg \
    && mv /tmp/ffmpeg-*/bin/ffprobe /usr/local/bin/ffprobe \
    && chmod +x /usr/local/bin/ffmpeg /usr/local/bin/ffprobe \
    && rm -rf /tmp/ffmpeg*

# Cài đặt thư viện Python tối thiểu cho R2 (S3-compatible) & Webhook
WORKDIR /app
RUN pip3 install --no-cache-dir \
    boto3 \
    requests \
    runpod

# Copy mã nguồn xử lý encode
COPY handler.py /app/handler.py

CMD ["python3", "-u", "/app/handler.py"]