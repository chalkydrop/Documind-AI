"""Evaluate answer quality with token F1 and retrieval hit@k.

Dataset format: one JSON object per line:
{"question": "...", "reference_answer": "...", "expected_sources": ["guide.txt"]}
"""
import argparse
import json
import re
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from rag import RAGEngine


def tokens(text):
    return re.findall(r"\w+", text.lower())


def token_f1(prediction, reference):
    """Token-overlap F1; intentionally lightweight and dependency-free."""
    pred, ref = tokens(prediction), tokens(reference)
    if not pred or not ref:
        return 0.0
    common = {}
    for token in pred:
        common[token] = common.get(token, 0) + 1
    overlap = 0
    for token in ref:
        if common.get(token, 0):
            overlap += 1
            common[token] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def evaluate(dataset_path, top_k=4, output_path=None):
    engine = RAGEngine()
    docs_dir = Path("data/sample_docs")
    documents = [
        {"source": path.name, "text": path.read_text(encoding="utf-8")}
        for path in docs_dir.glob("*.txt")
    ]
    if not documents:
        raise SystemExit("No .txt files found in data/sample_docs. Add evaluation documents there.")
    engine.index_documents(documents)

    rows = [json.loads(line) for line in Path(dataset_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    results = []
    for row in rows:
        result = engine.answer(row["question"], top_k=top_k)
        f1 = token_f1(result["answer"], row["reference_answer"])
        expected = set(row.get("expected_sources", []))
        retrieved = {item["source"] for item in result["sources"]}
        hit = int(not expected or bool(expected & retrieved))
        results.append({
            "question": row["question"],
            "answer": result["answer"],
            "token_f1": round(f1, 4),
            "retrieval_hit": hit,
            "retrieved_sources": sorted(retrieved),
        })

    summary = {
        "questions": len(results),
        "mean_token_f1": round(sum(x["token_f1"] for x in results) / max(len(results), 1), 4),
        "retrieval_hit_rate": round(sum(x["retrieval_hit"] for x in results) / max(len(results), 1), 4),
        "top_k": top_k,
        "results": results,
    }
    rendered = json.dumps(summary, indent=2)
    print(rendered)
    if output_path:
        Path(output_path).write_text(rendered + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the DocuMind RAG pipeline.")
    parser.add_argument("--dataset", default="data/eval_questions.jsonl")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--output", default="evaluation_results.json")
    args = parser.parse_args()
    evaluate(args.dataset, args.top_k, args.output)
