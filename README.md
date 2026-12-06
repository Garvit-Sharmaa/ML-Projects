# Enterprise Machine Learning & AI Architect Portfolio


This repository is not a collection of academic scripts or Jupyter Notebooks. It is a **production-grade microservice architecture** showcasing how to build, containerize, and deploy cutting-edge AI models at scale.

## 📁 Repository Structure

```text
.
├── enterprise_rag_system/   # Local-first Enterprise RAG system (Qdrant, LlamaIndex, Ollama, Streamlit, Ragas, Airflow)
├── Portfolio-Hub/           # Nexus ML Hub — Next.js frontend + FastAPI Docker orchestrator
│   ├── backend/             # FastAPI orchestrator (main.py, projects_config.json)
│   └── frontend/            # Next.js 16 + React 19 dashboard
├── microservices/           # 19 containerized MANGO-tier ML microservices
├── legacy/                  # 5 standalone legacy ML & OpenCV projects
└── README.md
```

## 🔍 Flagship Project: Enterprise RAG System (`enterprise_rag_system/`)

A privacy-first, local Retrieval-Augmented Generation (RAG) system designed for factual internal document QA with zero external API data exfiltration.

### Architecture & Pipeline
* **Vector Database (`docker-compose.yml`, `src/vector_db.py`)**: Qdrant (`qdrant/qdrant:latest` on ports `6333` REST / `6334` gRPC) storing 384-dimensional Cosine-indexed vectors in the `enterprise_rag_docs` collection.
* **Chunking & Embeddings (`src/embedding_pipeline.py`)**: LlamaIndex `SentenceSplitter` (`chunk_size=512`, `chunk_overlap=50`) paired with local `BAAI/bge-small-en-v1.5` HuggingFace embeddings.
* **Two-Stage Retrieval & Re-ranking (`src/retrieval.py`)**: Dense vector retrieval (top 10 candidates) followed by cross-encoder re-ranking via `BAAI/bge-reranker-base` (`top_n=3`).
* **Local LLM Generation (`src/llm_generation.py`)**: LlamaIndex `RetrieverQueryEngine` backed by local `Ollama` (`llama3`, `temperature=0.1`) for strictly grounded responses.
* **Two-Pane Evidence UI (`src/ui/app.py`)**: Custom-styled Streamlit portal featuring a chat dialogue pane on the left and a live **Context & Evidence** citation pane (with similarity scores and source metadata) on the right.
* **Automated Evaluation (`src/evaluation.py`)**: Ragas evaluation pipeline measuring `faithfulness` and `answer_relevancy` using `ChatOllama` (`llama3`) as a local LLM-as-a-Judge.
* **Scheduled Ingestion (`dags/ingestion_dag.py`)**: Apache Airflow DAG (`enterprise_rag_ingestion`) configured for nightly (`0 0 * * *`) document ingestion into Qdrant.

### Running the Enterprise RAG System
```bash
cd enterprise_rag_system

# 1. Start Qdrant vector database
docker-compose up -d

# 2. Install Python dependencies and pull the local LLM
pip install -r requirements.txt
ollama pull llama3

# 3. Ingest documents from data/ into Qdrant
python src/vector_db.py

# 4. Launch the Streamlit UI
streamlit run src/ui/app.py
```

## 🚀 The Nexus ML Hub (Master Architecture)

To manage the microservice ecosystem, I engineered the **Nexus ML Hub** (`Portfolio-Hub/`). 
It acts as a centralized command center, built on a Next.js 16 (React 19) frontend with a FastAPI orchestration backend (`projects_config.json`). It dynamically inspects `docker-compose` state and lets you start, stop, and interact with any of the 19 Dockerized microservices below locally. 

## 🧠 Elite-Tier Microservices

All 19 projects in `microservices/` are containerized FastAPI/Kafka/PySpark services registered in `Portfolio-Hub/backend/projects_config.json` (the 5 standalone scripts and notebooks are preserved separately in `legacy/`). Here is the orchestrated ecosystem:

### 1. NLP & Large Language Models
* **Medical Diagnostic Chatbot (`LLaMA / LangChain`)**: An end-to-end RAG system leveraging quantized LLaMA models to provide medical insights based on clinical documents.
* **Content Moderation API (`HuggingFace RoBERTa`)**: A real-time REST API that intercepts user comments and runs them through a RoBERTa transformer to predict toxicity across 6 vectors.
* **Speech Recognition Engine (`OpenAI Whisper`)**: A fully offline, GPU-accelerated voice transcription microservice using OpenAI's Whisper, complete with a live browser-based recording interface.
* **Neural TTS API (`PyTorch VITS`)**: An offline Text-to-Speech synthesis engine using the state-of-the-art VITS architecture to generate ultra-realistic human speech.
* **Abstractive Summarization API (`HuggingFace BART`)**: A deep learning content intelligence API that utilizes BART to comprehend and generate fluid, abstractive summaries of long documents.
* **Realtime Twitter Sentiment Kafka Stream**: An enterprise data-streaming architecture that ingests live social media feeds via Apache Kafka and scores sentiment using VADER/Transformers on the fly.

### 2. Computer Vision & Autonomous Systems
* **Action Recognition API (`Detectron2 / PyTorch LSTM`)**: The crown jewel. Uses Facebook's Detectron2 to extract skeletal keypoints and passes the sequences through an LSTM to classify human actions in video.
* **Autopilot Vision API (`OpenCV Headless`)**: Autonomous driving telemetry that performs advanced Edge Detection and Hough Transforms to map lane boundaries dynamically.
* **Real-Time Drowsiness Detection (`FastAPI WebSockets / Keras CNN`)**: A fleet monitoring dashboard that streams live webcam frames via WebSockets, using a CNN to detect if a driver is falling asleep.
* **Real-Time Face Surveillance (`PyTorch FaceNet / WebRTC`)**: A scalable biometric tracking system streaming live webcam data via WebSockets for real-time target identification.
* **Distracted Driver Dashcam API (`PyTorch ResNet50`)**: Processes dashcam images through a fine-tuned ResNet50 backbone to instantly detect dangerous driver behaviors (e.g., texting, drinking).
* **Brain Tumor Detection (`FastAPI / ONNX`)**: A high-precision clinical image analysis tool that classifies MRI scans for tumor presence, exported to ONNX for lightning-fast inference on edge devices.
* **Document AI API (`PyTorch EasyOCR`)**: An intelligent document processing engine that extracts optical characters from images with 80+ language support.
* **AI Colorization API (`OpenCV DNN / Caffe`)**: A neural restoration studio that predicts color channels (a, b) from grayscale historical photos, merging them back into high-quality color images.

### 3. Big Data & Tabular Deep Learning
* **Loan Default Prediction (`PySpark / MLflow`)**: A massive-scale Big Data pipeline utilizing Apache Spark for distributed ETL processing and MLflow for strict model tracking and registry.
* **Cardiology Diagnostic API (`XGBoost / PCA`)**: A clinical tabular API that processes 279 ECG metrics. It handles intelligent imputation and dimensionality reduction before running an XGBoost engine to classify 16 unique Arrhythmia conditions.
* **Mechanisms of Action (MoA) Prediction (`PyTorch Neural Network`)**: A heavily optimized Multi-Layer Perceptron (MLP) built in PyTorch to predict biological responses to various drugs based on gene expression data.
* **Million Songs Recommendation Engine (`ALS / FAISS`)**: An implicit collaborative filtering system using Alternating Least Squares (ALS) and Facebook AI Similarity Search (FAISS) for sub-millisecond approximate nearest neighbor retrieval.
* **Anomaly Detection in Stock Prices (`yfinance / Isolation Forest`)**: A time-series financial endpoint that pulls live stock data and utilizes unsupervised learning to flag anomalous market crashes or surges.

## ⚙️ Engineering Standards

As a seasoned architect, I strictly adhere to modern MLOps principles across this repository:
- **Containerization First**: Every single project is fully Dockerized (`Dockerfile` & `docker-compose.yml`) ensuring absolute environment parity across local, staging, and production.
- **RESTful Orchestration**: All model inferences are exposed via asynchronous `FastAPI` endpoints, strictly decoupled from the model logic.
- **Modern AI Tooling**: You will not find outdated Keras/TensorFlow 1.x code here. The repository utilizes `PyTorch`, `HuggingFace Transformers`, `XGBoost`, and `OpenAI` tooling.
- **CI/CD Ready**: The structural integrity of the `src/` modules means these services are ready to be plugged into Jenkins, GitHub Actions, or Kubernetes clusters immediately.

## 🛠️ How to Boot the Nexus ML Hub

Start the FastAPI orchestrator backend and the Next.js frontend in two terminals:

**1. Backend Orchestrator (`Portfolio-Hub/backend`)**
```bash
cd Portfolio-Hub/backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8080
```

**2. Frontend Dashboard (`Portfolio-Hub/frontend`)**
```bash
cd Portfolio-Hub/frontend
npm install
npm run dev
```

Access the Nexus Hub at `http://localhost:3000` to start, stop, and interact with the deployed AI services (or spin up any individual microservice directly via `docker-compose up --build` inside its `microservices/<project>/` folder).

---
*"Good architecture is not about building the model; it's about building the system that serves the model."*
