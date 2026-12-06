import os
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.qdrant import QdrantVectorStore

# We import the processing function from our previous module
from embedding_pipeline import process_documents, EMBEDDING_MODEL_NAME

# Configuration
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "enterprise_rag_docs"
# bge-small-en-v1.5 has an embedding dimension of 384
VECTOR_DIMENSION = 384 

def init_qdrant_client():
    """Initializes the Qdrant Client."""
    print(f"Connecting to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}...")
    # In production, you would use Qdrant Cloud or a remote server with an API key.
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    return client

def create_collection_if_not_exists(client: QdrantClient):
    """Creates the schema (collection) in Qdrant if it doesn't already exist."""
    collections = [col.name for col in client.get_collections().collections]
    
    if COLLECTION_NAME not in collections:
        print(f"Creating new collection: {COLLECTION_NAME}")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_DIMENSION, 
                distance=Distance.COSINE # Cosine distance is standard for HuggingFace embeddings
            ),
        )
        print("Collection created successfully.")
    else:
        print(f"Collection '{COLLECTION_NAME}' already exists.")

def ingest_data_to_qdrant():
    """Reads documents, chunks them, embeds them, and stores them in Qdrant."""
    client = init_qdrant_client()
    create_collection_if_not_exists(client)
    
    # 1. Process documents (Chunk & Embed) using our previous pipeline
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    nodes = process_documents(data_path)
    
    # 2. Setup LlamaIndex Qdrant Vector Store
    print("Setting up Qdrant Vector Store...")
    vector_store = QdrantVectorStore(
        client=client, 
        collection_name=COLLECTION_NAME
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    # 3. Insert nodes into the database
    print(f"Inserting {len(nodes)} nodes into Qdrant...")
    # VectorStoreIndex automatically hashes node IDs and handles upserts
    index = VectorStoreIndex(
        nodes=nodes,
        storage_context=storage_context,
        show_progress=True
    )
    print("Ingestion complete!")
    return index

if __name__ == "__main__":
    # Test the Vector DB pipeline locally
    try:
        ingest_data_to_qdrant()
    except Exception as e:
        print(f"\n[ERROR] Failed to connect to Qdrant or ingest data: {e}")
        print("Ensure that your Docker container is running: `docker-compose up -d`")
