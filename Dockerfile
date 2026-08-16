FROM paddlepaddle/paddle:3.3.1-gpu-cuda12.9-cudnn9.9

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Set work directory
WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Ultralytics needs dill to unpickle the bundled detector weights. Without it
# installed here, it pip-installs dill on first inference, so the container
# needs working internet before it can serve a single frame.
RUN pip install --no-cache-dir dill

# Bake the PaddleOCR weights into the image. They are otherwise downloaded on
# first use into ~/.paddlex, which means a fresh container cannot start without
# internet - a bad property for an on-site deployment where the gate machine may
# be offline or behind a slow link.
#
# paddle in this base image is a GPU build and refuses to import without
# libcuda.so.1, which is not present during a build. The CUDA compat library
# shipped in the image satisfies the link so the weights can be fetched here;
# nothing is executed on a GPU.
COPY utils/__init__.py utils/paddleocr_config.py /tmp/build/utils/
RUN cd /tmp/build \
    && LD_LIBRARY_PATH=/usr/local/cuda-12.9/compat:$LD_LIBRARY_PATH python -c "\
from paddleocr import PaddleOCR; \
from utils.paddleocr_config import paddleocr_kwargs; \
PaddleOCR(**paddleocr_kwargs(lang='en')); \
print('PaddleOCR models cached into the image')" \
    && rm -rf /tmp/build

# Copy application code
COPY . .

# Expose ports for both services
EXPOSE 7862 7863

# Default command (can be overridden in docker-compose)
CMD ["python", "main.py"]
