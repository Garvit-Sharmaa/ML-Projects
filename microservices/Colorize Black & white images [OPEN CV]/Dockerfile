FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y wget && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create models directory
RUN mkdir -p /app/models

# Download the Caffe model weights (130MB)
RUN wget -q -O /app/models/colorization_release_v2.caffemodel https://eecs.berkeley.edu/~rich.zhang/projects/2016_colorization/files/demo_v2/colorization_release_v2.caffemodel

# Copy remaining model files (prototxt and pts_in_hull)
COPY models/ /app/models/
COPY pts_in_hull.npy /app/models/

COPY src/ /app/src/

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
