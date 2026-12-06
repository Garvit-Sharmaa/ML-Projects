import streamlit as st
import sys
import os

# Add the src directory to the path so we can import our backend logic
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from llm_generation import build_query_engine, get_rag_response

# 1. Configure Page Setup FIRST (Streamlit requires set_page_config as the first command)
st.set_page_config(
    page_title="Enterprise RAG Portal",
    page_icon="🔍",
    layout="wide", # Maximize data density
    initial_sidebar_state="collapsed"
)

# 2. Inject Custom CSS (Anti-Slop Design)
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# Load the utilitarian styles
css_path = os.path.join(os.path.dirname(__file__), "style.css")
if os.path.exists(css_path):
    local_css(css_path)

@st.cache_resource(show_spinner="Initializing RAG pipeline (Qdrant, Reranker, Ollama)...")
def load_query_engine():
    return build_query_engine()

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "latest_citations" not in st.session_state:
    st.session_state.latest_citations = []

# --- Header ---
st.markdown("## 🔍 Enterprise Retrieval-Augmented Generation")
st.markdown("**Strictly Factual. Zero Hallucination Target.**")
st.markdown("---")

# --- Two-Pane Layout ---
col_chat, col_evidence = st.columns([1.2, 1])

# --- LEFT PANE: The Dialogue ---
with col_chat:
    st.markdown("### Dialogue")
    
    # Render previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
    # Input box
    if prompt := st.chat_input("Query the internal knowledge base..."):
        # Display user prompt
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display assistant response with loading indicator
        with st.chat_message("assistant"):
            with st.spinner("Retrieving semantic chunks & generating response..."):
                try:
                    # Call our cached RAG backend
                    engine = load_query_engine()
                    raw_response = get_rag_response(prompt, engine=engine)
                    answer = raw_response.response
                    
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    
                    # Store citations to render in the right pane
                    st.session_state.latest_citations = raw_response.source_nodes
                    st.rerun() # Refresh to update the evidence pane
                    
                except Exception as e:
                    st.error(f"SYSTEM ERROR: {str(e)}")
                    st.error("Is Docker Qdrant running? Is Ollama running?")

# --- RIGHT PANE: The Evidence (Citations) ---
with col_evidence:
    st.markdown("### Context & Evidence")
    
    if not st.session_state.latest_citations:
        st.info("Awaiting query to populate evidence.")
    else:
        st.success(f"Retrieved {len(st.session_state.latest_citations)} highly relevant document chunks.")
        
        # Display each retrieved node strictly
        for i, node in enumerate(st.session_state.latest_citations):
            # We use an expander with a clear, functional title
            with st.expander(f"Citation [{i+1}] | Score: {node.score:.4f}", expanded=True):
                # Using code block for markdown to look like raw data extraction
                st.code(node.get_content(), language="markdown")
                
                # If there's file metadata, show it
                metadata = node.metadata
                if metadata and 'file_name' in metadata:
                    st.caption(f"Source: {metadata['file_name']}")
