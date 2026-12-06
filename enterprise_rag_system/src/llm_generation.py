from llama_index.llms.ollama import Ollama
from llama_index.core import Settings
from llama_index.core.query_engine import RetrieverQueryEngine

# Import our retrieval setup from the previous module
from retrieval import setup_retriever

# --- 1. LLM Configuration ---
# In an enterprise environment, we use local models to prevent data exfiltration.
# Ollama provides a lightweight local inference server. 
# We'll default to 'llama3' (8B parameters), which runs well on modern laptops and provides excellent reasoning.
LLM_MODEL_NAME = "llama3"
_query_engine = None


def build_query_engine():
    """Assembles the Retriever, Re-ranker, and LLM into a unified Pipeline."""
    print(f"Configuring local LLM: {LLM_MODEL_NAME} via Ollama...")
    # We set a temperature of 0.1 for RAG. We want the LLM to be factual and rely
    # heavily on the retrieved context, not be "creative" and hallucinate.
    llm = Ollama(model=LLM_MODEL_NAME, request_timeout=120.0, temperature=0.1)
    Settings.llm = llm

    # Get our highly accurate retriever and cross-encoder
    retriever, reranker = setup_retriever()
    
    print("Assembling the RetrieverQueryEngine...")
    # The QueryEngine takes the user query, uses the retriever to get nodes, 
    # passes them through the node_postprocessors (our cross-encoder reranker), 
    # and then injects the top nodes into a prompt template for the LLM to answer.
    query_engine = RetrieverQueryEngine.from_args(
        retriever=retriever,
        node_postprocessors=[reranker],
        llm=llm
    )
    
    return query_engine


def get_query_engine():
    """Returns a cached singleton QueryEngine to avoid reloading models per query."""
    global _query_engine
    if _query_engine is None:
        _query_engine = build_query_engine()
    return _query_engine


def ask_question(query_str: str):
    engine = get_query_engine()
    
    print(f"\n[USER QUESTION]: {query_str}")
    print("\nThinking... (Retrieving context -> Re-ranking -> Generating Response)")
    
    response = engine.query(query_str)
    
    print("\n--- [FINAL ANSWER] ---")
    print(response.response)
    
    print("\n--- [Citations (Context Used)] ---")
    for node in response.source_nodes:
        print(f"- Node Score: {node.score:.4f} | Snippet: {node.get_content()[:100]}...")


def get_rag_response(query_str: str, engine=None):
    """
    Returns the raw response object (including source nodes and the LLM answer) 
    for programmatic consumption by the UI.
    """
    active_engine = engine if engine is not None else get_query_engine()
    return active_engine.query(query_str)

if __name__ == "__main__":
    test_query = "What was the customer support ticket resolution reduction in Q3, and what caused it?"
    try:
        ask_question(test_query)
    except Exception as e:
        print(f"\n[ERROR] Generation failed: {e}")
        print("Make sure the Ollama app is running locally and you have pulled the model: `ollama pull llama3`")
