"""
evaluator.py
------------
Model evaluation using a QA evaluation approach.
Creates a ground-truth Q&A dataset from the sales statistics,
then scores the RAG pipeline's answers for correctness.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class QAPair:
    question: str
    ground_truth: str
    category: str


@dataclass
class EvalResult:
    question: str
    ground_truth: str
    predicted: str
    score: float          # 0.0 – 1.0
    feedback: str
    category: str
    correct: bool


def build_eval_dataset(stats: dict) -> list:
    """
    Create ground-truth Q&A pairs directly from computed statistics.
    These are factual questions with verifiable numeric answers.
    """
    by_product_sum = stats["by_product"]["sum"]
    by_region_sum = stats["by_region"]["sum"]
    by_year = stats["by_year"]

    pairs = [
        QAPair(
            question="What is the total sales revenue across all transactions?",
            ground_truth=f"The total sales revenue is {stats['total_sales']:,}.",
            category="overall",
        ),
        QAPair(
            question="How many transactions are in the dataset?",
            ground_truth=f"There are {stats['total_transactions']} transactions in the dataset.",
            category="overall",
        ),
        QAPair(
            question="What is the average transaction sales value?",
            ground_truth=f"The average transaction sales value is {stats['avg_sales']}.",
            category="overall",
        ),
        QAPair(
            question="Which product has the highest total sales?",
            ground_truth=f"Widget A has the highest total sales at {by_product_sum['Widget A']:,}.",
            category="product",
        ),
        QAPair(
            question="Which product has the lowest total sales?",
            ground_truth=f"Widget D has the lowest total sales at {by_product_sum['Widget D']:,}.",
            category="product",
        ),
        QAPair(
            question="Which region generates the most sales?",
            ground_truth=f"The West region generates the most sales at {by_region_sum['West']:,}.",
            category="region",
        ),
        QAPair(
            question="What is the overall average customer satisfaction score?",
            ground_truth=f"The overall average customer satisfaction score is {stats['avg_satisfaction']} out of 5.",
            category="satisfaction",
        ),
        QAPair(
            question="What is the average customer age?",
            ground_truth=f"The average customer age is {stats['avg_customer_age']} years.",
            category="demographics",
        ),
        QAPair(
            question="What is the gender distribution of customers?",
            ground_truth=(
                f"Female customers make up {stats['gender_distribution'].get('Female', 'N/A')} "
                f"and Male customers make up {stats['gender_distribution'].get('Male', 'N/A')} of the customer base."
            ),
            category="demographics",
        ),
        QAPair(
            question="What were the total sales in 2022?",
            ground_truth=f"Total sales in 2022 were {by_year.get('2022', 'N/A'):,}.",
            category="time_series",
        ),
    ]
    return pairs


def _extract_numbers(text: str) -> list:
    """Extract all numbers (int/float) from a text string."""
    return [float(n.replace(",", "")) for n in re.findall(r"[\d,]+\.?\d*", text)]


def score_answer(predicted: str, ground_truth: str) -> tuple:
    """
    Heuristic scoring: checks keyword overlap + numeric accuracy.
    Returns (score: float, feedback: str).
    """
    pred_lower = predicted.lower()
    truth_lower = ground_truth.lower()

    # Extract key words from ground truth (nouns/values)
    truth_words = set(re.findall(r"\b\w{4,}\b", truth_lower))
    pred_words = set(re.findall(r"\b\w{4,}\b", pred_lower))
    keyword_overlap = len(truth_words & pred_words) / max(len(truth_words), 1)

    # Extract and compare numbers
    truth_nums = set(_extract_numbers(ground_truth))
    pred_nums = set(_extract_numbers(predicted))

    numeric_score = 0.0
    if truth_nums:
        matched = sum(1 for t in truth_nums if any(abs(t - p) / max(abs(t), 1) < 0.05 for p in pred_nums))
        numeric_score = matched / len(truth_nums)

    # Composite score: 50% keywords, 50% numeric accuracy
    if truth_nums:
        score = 0.5 * keyword_overlap + 0.5 * numeric_score
    else:
        score = keyword_overlap

    score = round(min(score, 1.0), 3)
    correct = score >= 0.5

    if score >= 0.75:
        feedback = "Excellent — answer closely matches ground truth with accurate figures."
    elif score >= 0.5:
        feedback = "Good — answer captures key points but may lack some specific numbers."
    elif score >= 0.25:
        feedback = "Partial — answer is relevant but missing important details or figures."
    else:
        feedback = "Poor — answer does not adequately address the question."

    return score, feedback


class RAGEvaluator:
    """
    Evaluates a RAG pipeline against the ground-truth dataset.
    Works with or without Ollama (uses retriever for context, skips LLM if unavailable).
    """

    def __init__(self, rag_chain, eval_pairs: list):
        self.rag = rag_chain
        self.eval_pairs = eval_pairs
        self.results: list = []

    def run(self, verbose: bool = True) -> list:
        self.results = []
        for i, pair in enumerate(self.eval_pairs):
            if verbose:
                print(f"  Evaluating [{i+1}/{len(self.eval_pairs)}]: {pair.question[:60]}...")
            try:
                output = self.rag.ask(pair.question)
                predicted = output["answer"]
            except Exception as e:
                predicted = f"[ERROR: {e}]"

            score, feedback = score_answer(predicted, pair.ground_truth)
            result = EvalResult(
                question=pair.question,
                ground_truth=pair.ground_truth,
                predicted=predicted,
                score=score,
                feedback=feedback,
                category=pair.category,
                correct=(score >= 0.5),
            )
            self.results.append(result)

        return self.results

    def summary(self) -> dict:
        if not self.results:
            return {}
        scores = [r.score for r in self.results]
        by_cat = {}
        for r in self.results:
            by_cat.setdefault(r.category, []).append(r.score)

        return {
            "total_questions": len(self.results),
            "avg_score": round(sum(scores) / len(scores), 3),
            "correct_count": sum(1 for r in self.results if r.correct),
            "accuracy_pct": round(100 * sum(1 for r in self.results if r.correct) / len(self.results), 1),
            "by_category": {cat: round(sum(v) / len(v), 3) for cat, v in by_cat.items()},
            "min_score": round(min(scores), 3),
            "max_score": round(max(scores), 3),
        }

    def to_dict_list(self) -> list:
        return [
            {
                "question": r.question,
                "ground_truth": r.ground_truth,
                "predicted": r.predicted[:300] + ("..." if len(r.predicted) > 300 else ""),
                "score": r.score,
                "correct": r.correct,
                "feedback": r.feedback,
                "category": r.category,
            }
            for r in self.results
        ]


if __name__ == "__main__":
    from knowledge_base import build_retriever
    from rag_chain import build_rag_chain

    print("Building knowledge base...")
    retriever, stats = build_retriever()
    rag = build_rag_chain(retriever)
    eval_pairs = build_eval_dataset(stats)

    print(f"\nRunning evaluation on {len(eval_pairs)} questions...")
    evaluator = RAGEvaluator(rag, eval_pairs)
    results = evaluator.run()
    summary = evaluator.summary()

    print(f"\n{'='*50}")
    print("EVALUATION SUMMARY")
    print(f"{'='*50}")
    print(json.dumps(summary, indent=2))
