FROM python:3.9-slim

WORKDIR /app

# Install dependencies required for OpenCV and compiling C++ extensions if needed
RUN apt-get update && apt-get install -y \
    libgl1 libglib2.0-0 wget git g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install PyTorch CPU directly
RUN pip install --no-cache-dir torch==1.13.1+cpu torchvision==0.14.1+cpu -f https://download.pytorch.org/whl/cpu/torch_stable.html

# Install the rest of the requirements without overwriting CPU PyTorch wheels
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Install Detectron2 CPU wheels for PyTorch 1.13
RUN pip install --no-cache-dir detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cpu/torch1.13/index.html

# Copy application files
COPY models/ /app/models/
COPY src/ /app/src/
COPY sample_video.mp4 /app/sample_video.mp4

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
