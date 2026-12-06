FROM python:3.10-slim

WORKDIR /app

# Install espeak-ng required by phonemizer / VITS tokenizer
RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.2.0+cpu --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Pre-download the VITS model to bake it into the image
RUN python -c "from transformers import VitsModel, AutoTokenizer; model = VitsModel.from_pretrained('kakao-enterprise/vits-ljs'); tokenizer = AutoTokenizer.from_pretrained('kakao-enterprise/vits-ljs')"

COPY src/ /app/src/

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
