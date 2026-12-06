from qdrant_client import QdrantClient
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "enterprise_rag_docs"

def setup_retriever():
    """Sets up the two-stage dense retriever and cross-encoder re-ranker."""
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL_NAME)
    print("Connecting to Qdrant...")
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    
    vector_store = QdrantVectorStore(
        client=client, 
        collection_name=COLLECTION_NAME
    )
    
    # Load the index from the vector store
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    
    # 1. Base Retrieval Phase: Retrieve top 10 candidates using dense vector similarity
    print("Initializing Dense Retriever (Top 10 candidates)...")
    base_retriever = index.as_retriever(similarity_top_k=10)
    
    # 2. Re-ranking Phase: Use a cross-encoder to heavily scrutinize the top 10
    # Cross-encoders evaluate the query and document *together*, which is slow 
    # but highly accurate. That's why we only run it on the top 10 candidates.
    print("Initializing Cross-Encoder Re-ranker (BAAI/bge-reranker-base)...")
    reranker = SentenceTransformerRerank(
        model="BAAI/bge-reranker-base", 
        top_n=3 # We only return the absolute best 3 documents to the LLM to save token cost
    )
    
    return base_retriever, reranker

def query_system(query_str: str):
    """Executes a query through the retrieval and re-ranking pipeline."""
    retriever, reranker = setup_retriever()
    
    print(f"\n[Query]: {query_str}")
    
    # Step 1: Base Retrieval
    nodes = retriever.retrieve(query_str)
    print(f"Retrieved {len(nodes)} candidates in phase 1.")
    
    # Step 2: Re-ranking
    # The reranker acts as a node postprocessor
    reranked_nodes = reranker.postprocess_nodes(nodes, query_str=query_str)
    print(f"Filtered down to {len(reranked_nodes)} highly relevant nodes in phase 2.")
    
    print("\n--- Final Results to feed to the LLM ---")
    for i, node in enumerate(reranked_nodes):
        print(f"\nRank {i+1} (Score: {node.score:.4f}):")
        print(node.get_content()[:200] + "...")

if __name__ == "__main__":
    test_query = "What was the customer support ticket resolution reduction in Q3, and what caused it?"
    try:
        query_system(test_query)
    except Exception as e:
        print(f"\n[ERROR] Retrieval failed: {e}")
