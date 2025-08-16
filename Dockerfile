FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

# Set needed environment variables
ENV DEBIAN_FRONTEND=noninteractive

# Install dependencies and Python 3.10
RUN apt-get update && apt-get install -y git git-lfs wget curl ca-certificates build-essential

RUN apt-get install -y python3.10 python3.10-venv python3.10-distutils python3-pip && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 && \
    rm -rf /var/lib/apt/lists/*


# copy model files and other necessary files
COPY . /home/app/
WORKDIR /home/app

RUN pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128 && \
    pip install diffusers transformers accelerate safetensors && \
    pip install runpod
