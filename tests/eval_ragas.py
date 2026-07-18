import os
import sys
from pathlib import Path
import json

# Ensure project root is in sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from langchain_ollama import ChatOllama, OllamaEmbeddings

from backend.core.config import settings
from backend.services.retrieve_service import RetrieveService
from backend.services.graph_service import GraphService
from backend.agents.graph_agent import GraphRAGAgent

def run_evaluation():
    # 1. Setup Local LLM and Embeddings for RAGAS Judge
    # Using Ollama for a 100% local evaluation pipeline.
    # Note: smaller models (7B) may show variance in reasoning-heavy metrics 
    # like faithfulness compared to GPT-4.
    judge_llm = ChatOllama(model=settings.OLLAMA_MODEL, temperature=0.0)
    judge_embeddings = OllamaEmbeddings(
        model=settings.EMBEDDING_MODEL,
        base_url=settings.OLLAMA_BASE_URL
    )

    # 2. Setup standard GraphRAG Agent
    graph_service = GraphService()
    retrieve_service = RetrieveService(graph_service=graph_service)
    agent = GraphRAGAgent(retrieve_service=retrieve_service)

    # 3. Define Test Dataset
    # 8-10 pairs based on the sample corpus
    test_cases = [
        {
            "question": "Who is Kaelen and what is he looking for?",
            "ground_truth": "Kaelen is a seasoned warrior and guardian of Veridia who is searching for the Sunstone.",
        },
        {
            "question": "Where is Lyra Blackwood from?",
            "ground_truth": "Lyra Blackwood is a rogue scholar from the Great Library of Aethelgard.",
        },
        {
            "question": "Why did Kaelen and Lyra form an alliance?",
            "ground_truth": "They formed an alliance because Lyra had texts detailing the Sunstone's location, and they wanted to claim it before The Iron Hand could.",
        },
        {
            "question": "Why did Lyra betray Kaelen at the Whispering Peaks?",
            "ground_truth": "Lyra betrayed Kaelen because she discovered the Sunstone required a powerful sacrifice to awaken, and she intended to use it to revive her fallen brother instead of saving Veridia.",
        },
        {
            "question": "Who did Lyra ally with after betraying Kaelen?",
            "ground_truth": "Lyra allied with The Iron Hand after betraying Kaelen.",
        },
        {
            "question": "Where did Kaelen confront Lyra for the final battle?",
            "ground_truth": "Kaelen confronted Lyra in the coastal fortress of Blacktide.",
        },
        {
            "question": "What happened to the Sunstone during the battle at Blacktide?",
            "ground_truth": "Lyra threw the Sunstone into the abyss below the fortress.",
        },
        {
            "question": "How did Lyra's relationships change over time?",
            "ground_truth": "Lyra was initially allied with Kaelen. In chapter 2, she betrayed him and allied with The Iron Hand. By chapter 3, she and Kaelen were bitter rivals.",
        }
    ]

    print("Generating answers using Agentic GraphRAG...")
    data_samples = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []
    }

    for idx, tc in enumerate(test_cases):
        print(f"[{idx+1}/{len(test_cases)}] Q: {tc['question']}")
        
        # Run agent
        result = agent.query(tc["question"], mode="detailed")
        
        data_samples["question"].append(tc["question"])
        data_samples["answer"].append(result["answer"])
        data_samples["contexts"].append(result["sources"])
        data_samples["ground_truth"].append(tc["ground_truth"])
        
        print(f"    A: {result['answer'][:100]}...")

    dataset = Dataset.from_dict(data_samples)

    print("\nRunning RAGAS evaluation with local Ollama judge...")
    
    # We explicitly pass the local models to the metrics
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    
    result = evaluate(
        dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=judge_embeddings,
    )

    print("\n=== Evaluation Results ===")
    print(result)

    # Save results
    output_path = Path(REPO_ROOT) / "tests" / "ragas_eval_results.csv"
    
    # RAGAS result object is usually a dictionary-like object
    # converting dataset to pandas to save detailed results
    df = result.to_pandas()
    df.to_csv(output_path, index=False)
    print(f"Detailed results saved to {output_path}")

if __name__ == "__main__":
    run_evaluation()
