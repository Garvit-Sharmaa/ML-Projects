import os
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings

# --- 1. Embedding Model Configuration ---
# In an enterprise environment, we avoid sending sensitive data to external APIs (like OpenAI).
# We use BAAI/bge-small-en-v1.5 because it's fast, lightweight, and highly ranked on the MTEB leaderboard.
# The embedding dimension for this model is 384.
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# --- 2. Chunking Strategy Configuration ---
# We use SentenceSplitter. It respects sentence boundaries, preventing context from being cut in half.
# Chunk size: 512 tokens (good balance for retrieving specific facts without losing surrounding context).
# Overlap: 50 tokens (ensures that if a concept spans two chunks, the retrieval still works).
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

_embed_model = None


def get_embed_model() -> HuggingFaceEmbedding:
    """Lazily initializes and caches the local HuggingFace embedding model."""
    global _embed_model
    if _embed_model is None:
        print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}...")
        _embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL_NAME)
        Settings.embed_model = _embed_model
    return _embed_model


def process_documents(data_dir: str):
    """
    Reads documents from the directory, chunks them, and generates embeddings.
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory '{data_dir}' not found.")

    embed_model = get_embed_model()
    print(f"Configuring chunker with size {CHUNK_SIZE} and overlap {CHUNK_OVERLAP}...")
    node_parser = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    print(f"Reading documents from {data_dir}...")
    # LlamaIndex's SimpleDirectoryReader handles multiple formats natively (.md, .pdf, etc.)
    documents = SimpleDirectoryReader(data_dir).load_data()
    print(f"Loaded {len(documents)} document(s).")

    # Parse documents into Nodes (Chunks)
    nodes = node_parser.get_nodes_from_documents(documents)
    print(f"Split documents into {len(nodes)} chunks (nodes).")

    # Generate embeddings for each chunk
    print("Generating embeddings (this may take a moment to download the model on the first run)...")
    for node in nodes:
        # We explicitly generate the embedding for the node's content
        node.embedding = embed_model.get_text_embedding(node.get_content())
    
    print("Embedding generation complete!")
    return nodes

if __name__ == "__main__":
    # Test the pipeline locally
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    processed_nodes = process_documents(data_path)
    
    # Print out the first node to verify
    if processed_nodes:
        first_node = processed_nodes[0]
        print("\n--- Verification ---")
        print(f"Text: {first_node.get_content()[:100]}...")
        print(f"Embedding vector length: {len(first_node.embedding)}")
