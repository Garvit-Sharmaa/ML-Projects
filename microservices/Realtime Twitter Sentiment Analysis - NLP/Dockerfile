FROM python:3.10-slim

WORKDIR /app

# Install build dependencies for confluent-kafka and flair
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    librdkafka-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ /app/src/

# We don't specify CMD here because the docker-compose specifies the command 
# based on whether it is a producer or consumer.
