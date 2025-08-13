# Use NVIDIA CUDA base image for GPU support
FROM nvidia/cuda:12.1-devel-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_VISIBLE_DEVICES=0
ENV INFERENCE=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    git \
    wget \
    curl \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create app directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip3 install --no-cache-dir -r requirements.txt

# Install DINOv2
RUN pip3 install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Copy application files
COPY . .

# Install the package in development mode
RUN pip install -e .

# Expose ports
EXPOSE 2096 8501

# Create entrypoint script
RUN echo '#!/bin/bash\n\n# Start the DINOv2 server in the background\npython3 -m dinov2_matching_demo.core.dino_server &\nSERVER_PID=$!\n\n# Wait a moment for the server to start\nsleep 3\n\n# Start Streamlit app\nstreamlit run dinov2_matching_demo/web/streamlit_app.py --server.port=8501 --server.address=0.0.0.0\n\n# Keep container running\nwait $SERVER_PID' > /app/entrypoint.sh && chmod +x /app/entrypoint.sh

# Set the entrypoint
ENTRYPOINT ["/app/entrypoint.sh"]