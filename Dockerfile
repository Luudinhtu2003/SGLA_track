FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive

# =========================
# System dependencies
# =========================
RUN apt-get update && apt-get install -y \
    build-essential \
    python3 python3-pip python3-dev \
    git vim nano \
    cmake \
    libgl1 libglib2.0-0 \
    libsm6 libxext6 libxrender-dev \
    libffi-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Python alias
RUN ln -s /usr/bin/python3 /usr/bin/python

WORKDIR /workspace

# =========================
# Upgrade pip tools (QUAN TRỌNG)
# =========================
RUN python3 -m pip install --upgrade pip setuptools wheel

# =========================
# PyTorch (CUDA 12.1)
# =========================
RUN pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu121

# =========================
# Copy requirements first (cache layer)
# =========================
COPY requirements.txt .

# Fix Visdom / build issues BEFORE install requirements
# Upgrade pip tools (QUAN TRỌNG)
RUN pip install --upgrade pip setuptools==70.0.0 wheel

ENV PIP_NO_BUILD_ISOLATION=1

RUN pip install --no-cache-dir visdom==0.1.8.9 --no-build-isolation

RUN pip install --no-cache-dir -r requirements.txt

# =========================
# Copy source code
# =========================
COPY . .

CMD ["bash"]