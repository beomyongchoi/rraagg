import os
import sys
import re
import pandas as pd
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

def run_evaluation():
    # Check for necessary libraries
    try:
        import pandas as pd
        import ragas
        import datasets
    except ImportError:
        print("Error: This script requires 'pandas', 'ragas', and 'datasets'.")
        print("Please install them locally: pip install pandas ragas datasets")
        return

    print("Initializing RAG Service for Evaluation...")
    rag_service = RAGService()
    
    # 1. Load Test Data from CSV
    csv_path = os.path.join(os.path.dirname(__file__), "ragas_data.csv")
    if not os.path.exists(csv_path):
        print(f"Error: Data file not found at {csv_path}")
        return
        
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Filter only rows with questions
    if "question" not in df.columns:
        print("Error: CSV must have a 'question' column.")
        return
        
    # --- Limit for testing ---
    # User requested to test with only 10 items initially
    # TEST_LIMIT = 10
    # if len(df) > TEST_LIMIT:
    #     print(f"Limiting test data to first {TEST_LIMIT} rows for faster testing...")
    #     df = df.head(TEST_LIMIT)
    # -------------------------
    
    questions = df["question"].tolist()
    
    # Check if ground_truth exists and has valid data
    has_ground_truth = False
    ground_truths = []
    if "ground_truth" in df.columns:
        # Check if there's at least one non-empty ground truth
        if df["ground_truth"].notna().any() and (df["ground_truth"] != "").any():
            has_ground_truth = True
            ground_truths = df["ground_truth"].fillna("").astype(str).tolist()
            print("Ground truth data detected.")
        else:
            print("Ground truth column exists but is empty. Skipping ground truth dependent metrics.")
    else:
        print("No 'ground_truth' column found. Skipping ground truth dependent metrics.")

    print(f"Running inference on {len(questions)} questions...")
    
    answers = []
    contexts = []
    
    for i, question in enumerate(questions):
        print(f"[{i+1}/{len(questions)}] Processing: {question[:30]}...")
        
        # 1. Retrieve
        docs = rag_service.history_aware_retriever.invoke({"input": question, "chat_history": []})
        retrieved_texts = [doc.page_content for doc in docs]
        contexts.append(retrieved_texts)
        
        # 2. Generate
        full_answer = ""
        for chunk in rag_service.invoke(question, []):
            if "answer" in chunk:
                full_answer += chunk["answer"]
        answers.append(full_answer)

    # 2. Construct Dataset for RAGAS
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
    }
    
    # Only add ground_truth if it exists
    if has_ground_truth:
        data["ground_truth"] = ground_truths
        
    dataset = Dataset.from_dict(data)
    

    print("Starting RAGAS Evaluation with HyperClova X...")
    
    # Metrics configuration
    metrics = [
        faithfulness,
        answer_relevancy,
    ]
    if has_ground_truth:
        metrics.append(context_precision)
        metrics.append(context_recall)

    # --- Configure RAGAS with ClovaX ---
    try:
        from rag_modules.llm import LLMFactory
        from langchain_core.language_models import BaseChatModel
        
        class JsonCleaningClovaX:
            """Wrapper to clean markdown code blocks from ClovaX output for RAGAS."""
            def __init__(self, llm):
                self.llm = llm
                
            def generate(self, messages, **kwargs):
                result = self.llm.generate(messages, **kwargs)
                for generation_list in result.generations:
                    for generation in generation_list:
                        self._clean_generation(generation)
                return result
            
            async def agenerate(self, messages, **kwargs):
                result = await self.llm.agenerate(messages, **kwargs)
                for generation_list in result.generations:
                    for generation in generation_list:
                        self._clean_generation(generation)
                return result

            def generate_prompt(self, prompts, **kwargs):
                result = self.llm.generate_prompt(prompts, **kwargs)
                for generation_list in result.generations:
                    for generation in generation_list:
                        self._clean_generation(generation)
                return result

            async def agenerate_prompt(self, prompts, **kwargs):
                result = await self.llm.agenerate_prompt(prompts, **kwargs)
                for generation_list in result.generations:
                    for generation in generation_list:
                        self._clean_generation(generation)
                return result

            def invoke(self, input, **kwargs):
                result = self.llm.invoke(input, **kwargs)
                self._clean_message(result)
                return result

            async def ainvoke(self, input, **kwargs):
                result = await self.llm.ainvoke(input, **kwargs)
                self._clean_message(result)
                return result
                
            def _clean_generation(self, generation):
                content = generation.text
                cleaned_content = self._strip_markdown(content)
                generation.text = cleaned_content
                if hasattr(generation, 'message'):
                    generation.message.content = cleaned_content

            def _clean_message(self, message):
                content = message.content
                cleaned_content = self._strip_markdown(content)
                message.content = cleaned_content

            def _strip_markdown(self, content):
                match = re.search(r"```(?:json)?\s*(.*?)\s*```", content, re.DOTALL)
                if match:
                    return match.group(1).strip()
                return content.strip()

            def __getattr__(self, name):
                return getattr(self.llm, name)

        # Initialize ClovaX models
        raw_llm = LLMFactory.create_llm()
        # Wrap the LLM
        clova_llm = JsonCleaningClovaX(raw_llm)
        clova_embeddings = LLMFactory.create_embeddings()
        
        # Assign to metrics
        for metric in [faithfulness, answer_relevancy, context_precision, context_recall]:
            if hasattr(metric, "llm"):
                metric.llm = clova_llm
            if hasattr(metric, "embeddings"):
                metric.embeddings = clova_embeddings
                
    except Exception as e:
        print(f"Error initializing ClovaX models: {e}")
        return

    # Results container
    all_results = []
    
    import time
    
    # Loop through each item to control rate limits
    for i in range(len(questions)):
        print(f"Evaluating item {i+1}/{len(questions)}...")
        
        # Create a single-item dataset
        single_data = {
            "question": [questions[i]],
            "answer": [answers[i]],
            "contexts": [contexts[i]],
        }
        if has_ground_truth:
            single_data["ground_truth"] = [ground_truths[i]]
            
        single_dataset = Dataset.from_dict(single_data)
        
        try:
            # Run evaluation for this single item
            result = evaluate(
                dataset=single_dataset,
                metrics=metrics,
                raise_exceptions=False # Don't crash the whole loop on one error
            )
            
            # Extract scores (result is a dict-like object)
            # We want the scores for the first (and only) row
            scores = result.to_pandas().iloc[0].to_dict()
            all_results.append(scores)
            
        except Exception as e:
            print(f"Error evaluating item {i+1}: {e}")
            # Append empty/NaN result to keep alignment
            empty_result = {m.name: None for m in metrics}
            # Add basic columns
            empty_result["question"] = questions[i]
            empty_result["answer"] = answers[i]
            empty_result["contexts"] = contexts[i]
            if has_ground_truth:
                empty_result["ground_truth"] = ground_truths[i]
            all_results.append(empty_result)

        # Sleep to respect rate limits (ClovaX is more generous but safe to wait a bit)
        if i < len(questions) - 1: # Don't sleep after the last one
            sleep_time = 1 
            print(f"Sleeping {sleep_time}s...")
            time.sleep(sleep_time)
    
    print("\nEvaluation Completed.")
    
    # Convert all results to DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Save results back to CSV
    output_path = os.path.join(os.path.dirname(__file__), "evaluation_results.csv")
    
    # If we processed correctly, results_df should have the scores.
    # We can merge with original df if needed, but results_df already has the data from the loop if we constructed it right.
    # However, 'evaluate' output usually contains the input columns too.
    # Let's just use results_df directly as it's built from the evaluation outputs.
    
    # Reorder columns to put question/answer first
    cols = ["question", "answer", "contexts"] 
    if has_ground_truth:
        cols.append("ground_truth")
    
    # Add metric columns
    metric_names = [m.name for m in metrics]
    cols.extend(metric_names)
    
    # Filter to only existing columns
    final_cols = [c for c in cols if c in results_df.columns]
    final_df = results_df[final_cols]
    
    final_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Detailed results saved to {output_path}")

if __name__ == "__main__":
    try:
        run_evaluation()
    except Exception as e:
        print(f"Evaluation failed: {e}")
