FROM python:3.10-slim

WORKDIR /app

# Install Java required for PySpark
RUN apt-get update && apt-get install -y --no-install-recommends \
    default-jre-headless \
    curl \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/default-java

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default command will just keep the container alive, allowing us to submit jobs via docker exec
CMD ["tail", "-f", "/dev/null"]
