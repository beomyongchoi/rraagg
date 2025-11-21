import os
import sys
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

# Add parent directory to path to import rag_modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_modules.pipeline import RAGService
from rag_modules.config import Config

def run_evaluation():
    print("Initializing RAG Service for Evaluation...")
    rag_service = RAGService()
    
    # 1. Prepare Test Data (Ground Truth)
    # This is a small sample. In production, load this from a file.
    test_questions = [
        "부실시공 감사 사례에 대해 알려줘",
        "안전관리비 부당 집행 사례가 있어?"
    ]
    
    # Ground truths are optional for some metrics but required for context_recall
    ground_truths = [
        ["A건설 아파트 부실시공 건이 있습니다."],
        ["B현장 안전관리비 유용 사례가 확인되었습니다."]
    ]
    
    print(f"Running inference on {len(test_questions)} questions...")
    
    answers = []
    contexts = []
    
    for question in test_questions:
        # We need to collect the answer and the retrieved contexts
        # Since rag_service.invoke returns a stream, we need to consume it
        full_answer = ""
        # Note: The current pipeline implementation hides the retrieved docs in the stream
        # To get contexts for RAGAS, we might need to access the retriever directly or modify the chain to return source documents.
        # For this example, we will use the retriever directly to simulate what the chain sees.
        
        # 1. Retrieve
        docs = rag_service.history_aware_retriever.invoke({"input": question, "chat_history": []})
        retrieved_texts = [doc.page_content for doc in docs]
        contexts.append(retrieved_texts)
        
        # 2. Generate (using the full chain for the answer)
        # We consume the stream
        for chunk in rag_service.invoke(question, []):
            if "answer" in chunk:
                full_answer += chunk["answer"]
        answers.append(full_answer)

    # 2. Construct Dataset for RAGAS
    data = {
        "question": test_questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    dataset = Dataset.from_dict(data)
    
    print("Starting RAGAS Evaluation...")
    
    # 3. Run Evaluation
    # Note: RAGAS requires OpenAI API key by default for metrics. 
    # You might need to configure it to use ClovaX if RAGAS supports it or use OpenAI.
    # Here we assume the environment is set up for RAGAS.
    
    results = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
    )
    
    print("\nEvaluation Results:")
    print(results)
    
    # Save results
    results.to_pandas().to_csv("evaluation_results.csv")
    print("Results saved to evaluation_results.csv")

if __name__ == "__main__":
    try:
        run_evaluation()
    except Exception as e:
        print(f"Evaluation failed: {e}")
        print("Note: RAGAS requires 'ragas' and 'datasets' libraries installed.")
        print("Also ensure you have the necessary API keys for the evaluation metrics (usually OpenAI).")
