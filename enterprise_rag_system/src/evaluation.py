import warnings
warnings.filterwarnings('ignore') # Suppress verbose Langchain warnings

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings

# Import our custom engine
from llm_generation import build_query_engine

def run_evaluation():
    print("Initializing RAG Evaluation Pipeline...")
    
    # 1. Setup the "LLM-as-a-Judge"
    # Ragas uses Langchain under the hood. We configure it to use our local Ollama model
    # to act as the evaluator, ensuring data still doesn't leave our network.
    evaluator_llm = ChatOllama(model="llama3")
    evaluator_embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    
    # 2. Define the Test Set (in production, you'd have hundreds of these)
    questions = [
        "What was the customer support ticket resolution reduction in Q3?",
        "What are the strategic goals for Q4?"
    ]
    ground_truths = [
        "Ticket resolution time was reduced by 45%.",
        "1. Scale Qdrant to 3 nodes. 2. Implement cross-encoder re-ranking. 3. Finetune Llama 3."
    ]
    
    answers = []
    contexts = []
    
    # 3. Generate Answers using our pipeline
    engine = build_query_engine()
    print("\nGenerating answers for the test set...")
    for q in questions:
        response = engine.query(q)
        answers.append(response.response)
        # Extract the text chunks used to answer
        contexts.append([node.get_content() for node in response.source_nodes])
        
    # 4. Format for Ragas
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    dataset = Dataset.from_dict(data)
    
    print("\nEvaluating outputs (This takes time as the LLM grades the responses)...")
    
    # 5. Run Evaluation
    # Faithfulness: Did the LLM hallucinate, or is the answer derived strictly from the context?
    # Answer Relevancy: Does the answer directly address the question?
    result = evaluate(
        dataset = dataset, 
        metrics=[faithfulness, answer_relevancy],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings
    )
    
    print("\n--- [EVALUATION RESULTS] ---")
    print(result)

if __name__ == "__main__":
    try:
        run_evaluation()
    except Exception as e:
        print(f"\n[ERROR] Evaluation failed: {e}")
