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

# Create utils directory and add the missing resize function
RUN mkdir -p utils
RUN echo 'import numpy as np\nfrom PIL import Image\n\ndef resize(img, target_res=224, resize=True, to_pil=True, edge=False, background=0):\n    original_width, original_height = img.size\n    original_channels = len(img.getbands())\n    if not edge:\n        canvas = np.zeros([target_res, target_res, 3], dtype=np.uint8)\n        canvas += background\n        if original_channels == 1:\n            canvas = np.zeros([target_res, target_res], dtype=np.uint8)\n            canvas += background\n        if original_height <= original_width:\n            if resize:\n                img = img.resize((target_res, int(np.around(target_res * original_height / original_width))), Image.Resampling.LANCZOS)\n            width, height = img.size\n            img = np.asarray(img)\n            canvas[(width - height) // 2: (width + height) // 2] = img\n        else:\n            if resize:\n                img = img.resize((int(np.around(target_res * original_width / original_height)), target_res), Image.Resampling.LANCZOS)\n            width, height = img.size\n            img = np.asarray(img)\n            canvas[:, (height - width) // 2: (height + width) // 2] = img\n    else:\n        if original_height <= original_width:\n            if resize:\n                img = img.resize((target_res, int(np.around(target_res * original_height / original_width))), Image.Resampling.LANCZOS)\n            width, height = img.size\n            img = np.asarray(img)\n            top_pad = (target_res - height) // 2\n            bottom_pad = target_res - height - top_pad\n            img = np.pad(img, pad_width=[(top_pad, bottom_pad), (0, 0), (0, 0)], mode="edge")\n        else:\n            if resize:\n                img = img.resize((int(np.around(target_res * original_width / original_height)), target_res), Image.Resampling.LANCZOS)\n            width, height = img.size\n            img = np.asarray(img)\n            left_pad = (target_res - width) // 2\n            right_pad = target_res - width - left_pad\n            img = np.pad(img, pad_width=[(0, 0), (left_pad, right_pad), (0, 0)], mode="edge")\n        canvas = img\n    if to_pil:\n        canvas = Image.fromarray(canvas)\n    return canvas' > utils/utils_correspondence.py

# Expose ports
EXPOSE 2096 8501

# Create entrypoint script
RUN echo '#!/bin/bash\n\n# Start the DINOv2 server in the background\npython3 dino_server.py &\nSERVER_PID=$!\n\n# Wait a moment for the server to start\nsleep 3\n\n# Start Streamlit app\nstreamlit run streamlit_app.py --server.port=8501 --server.address=0.0.0.0\n\n# Keep container running\nwait $SERVER_PID' > /app/entrypoint.sh && chmod +x /app/entrypoint.sh

# Set the entrypoint
ENTRYPOINT ["/app/entrypoint.sh"]