"""Evaluate Cirrus end to end: retrieval hits, answer/refusal behaviour, citations and latency.

    python evaluate.py

Writes evaluation/evaluation_results.csv (one row per question) and
evaluation/performance_summary.csv (aggregate metrics).

This is a smoke-test sized set (14 questions). Hit@5 is category-level: a hit means a chunk
from the expected source category was retrieved, not that the exact evidence sentence was.
"""

import time

import pandas as pd

from cirrus_rag import answer
from cirrus_retrieval import PROJECT_DIR, get_embeddings, load_vector_collection, retrieve

RETRIEVAL = {"k": 5, "fetch_k": 20, "search_type": "mmr", "threshold": 0.40, "lambda_mult": 0.7}

# (question, expected source categories; empty = out of scope, the right answer is a refusal)
QUESTIONS = [
    ("What is Amazon S3?", {"documentation", "whitepaper", "tutorial"}),
    ("What are the different Amazon S3 storage classes?", {"documentation", "whitepaper"}),
    ("What is Amazon EC2?", {"whitepaper"}),
    ("What is AWS Lambda used for?", {"whitepaper"}),
    ("How does Netflix use AWS infrastructure?", {"case_study"}),
    ("What are the benefits of cloud computing?", {"whitepaper"}),
    ("What is S3 Versioning?", {"documentation"}),
    ("What consistency model does Amazon S3 provide?", {"documentation"}),
    ("How durable is data stored in Amazon S3?", {"documentation", "whitepaper", "tutorial"}),
    ("What use cases does the Amazon S3 intro video mention?", {"tutorial"}),
    ("What is Amazon DynamoDB?", {"whitepaper"}),
    ("Who won the FIFA World Cup in 2022?", set()),
    ("What is the recipe for chocolate cake?", set()),
    ("How do I create a Google Cloud Storage bucket?", set()),
]


def evaluate():
    rows = []

    # Load the model and index before timing anything, so question 1 isn't charged for startup
    get_embeddings().embed_query("warm up")
    load_vector_collection()

    for question, expected in QUESTIONS:
        started = time.perf_counter()
        selected = retrieve(question, **RETRIEVAL)["selected"]
        retrieval_seconds = time.perf_counter() - started

        result = answer(question, selected)
        categories = sorted({r["metadata"]["category"] for r in selected})

        rows.append({
            "question": question,
            "in_domain": bool(expected),
            "expected_categories": sorted(expected),
            "retrieved_categories": categories,
            "hit_at_5": bool(expected & set(categories)) if expected else None,
            "answered": not result["refused"],
            "has_citations": bool(result["cited"]),
            "cited_sources": len(result["cited"]),
            "retrieval_seconds": round(retrieval_seconds, 2),
            "generation_seconds": result["latency_seconds"],
            "answer": result["answer"]
        })

        # Stay well inside Groq's free-tier rate limits
        time.sleep(1)

    results = pd.DataFrame(rows)
    in_domain = results[results.in_domain]
    out_domain = results[~results.in_domain]
    answered = in_domain[in_domain.answered]

    summary = pd.DataFrame([
        ("Questions (in-domain / out-of-scope)", f"{len(in_domain)} / {len(out_domain)}"),
        ("Source Hit@5 (category-level)", f"{in_domain.hit_at_5.mean():.0%}"),
        ("In-domain answer rate", f"{in_domain.answered.mean():.0%}"),
        ("Citation coverage of answers", f"{answered.has_citations.mean():.0%}" if len(answered) else "n/a"),
        ("Out-of-scope refusal accuracy", f"{(~out_domain.answered).mean():.0%}"),
        ("Median retrieval latency", f"{results.retrieval_seconds.median():.2f} s"),
        ("Median generation latency (in-domain)", f"{in_domain.generation_seconds.median():.2f} s"),
    ], columns=["Metric", "Result"])

    out_dir = PROJECT_DIR / "evaluation"
    out_dir.mkdir(exist_ok=True)
    results.to_csv(out_dir / "evaluation_results.csv", index=False)
    summary.to_csv(out_dir / "performance_summary.csv", index=False)

    print(summary.to_string(index=False))
    return results, summary


if __name__ == "__main__":
    evaluate()
