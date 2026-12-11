
import json
from pathlib import Path
from datetime import datetime, timezone

from app.database.hybrid_retrieval import hybrid_search


# Fixed experiment configuration
RRF_K = 60
FINAL_RESULT_LIMIT = 5
CANDIDATE_DEPTHS = [5, 10, 20]


# Evaluation metrics

def precision_at_k(retrieved_ids, relevant_ids, k=5):
    retrieved = retrieved_ids[:k]

    if not retrieved:
        return 0.0

    relevant_count = sum(
        1 for evidence_id in retrieved
        if evidence_id in relevant_ids
    )

    return relevant_count / k


def recall_at_k(retrieved_ids, relevant_ids, k=5):
    if not relevant_ids:
        return 0.0

    retrieved = retrieved_ids[:k]

    relevant_count = sum(
        1 for evidence_id in retrieved
        if evidence_id in relevant_ids
    )

    return relevant_count / len(relevant_ids)


def reciprocal_rank(retrieved_ids, relevant_ids):
    for rank, evidence_id in enumerate(retrieved_ids, start=1):
        if evidence_id in relevant_ids:
            return 1 / rank

    return 0.0


# Evaluate one candidate depth

def evaluate_retrieval(candidate_limit=10):
    if candidate_limit <= 0:
        raise ValueError("candidate_limit must be greater than 0.")

    dataset_path = Path(
        "data/evaluations/retrieval_ground_truth.json"
    )

    with open(dataset_path, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    precision_scores = []
    recall_scores = []
    reciprocal_rank_scores = []

    for item in dataset["evaluation_dataset"]:
        query = item["query"]
        relevant_ids = set(item["relevant_evidence_ids"])

        results = hybrid_search(
            query,
            limit=FINAL_RESULT_LIMIT,
            rrf_k=RRF_K,
            candidate_limit=candidate_limit
        )

        retrieved_ids = [
            result["evidence_id"]
            for result in results
        ]

        precision = precision_at_k(
            retrieved_ids,
            relevant_ids,
            k=FINAL_RESULT_LIMIT
        )

        recall = recall_at_k(
            retrieved_ids,
            relevant_ids,
            k=FINAL_RESULT_LIMIT
        )

        rr = reciprocal_rank(
            retrieved_ids,
            relevant_ids
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        reciprocal_rank_scores.append(rr)

    total_queries = len(dataset["evaluation_dataset"])

    if total_queries == 0:
        print("No evaluation queries found.")
        return None

    return {
        "candidate_limit": candidate_limit,
        "rrf_k": RRF_K,
        "final_result_limit": FINAL_RESULT_LIMIT,
        "precision": sum(precision_scores) / total_queries,
        "recall": sum(recall_scores) / total_queries,
        "mrr": sum(reciprocal_rank_scores) / total_queries
    }


# Run candidate depth experiments

def run_candidate_depth_experiments():
    experiment_results = []

    print("\n========== CANDIDATE DEPTH TUNING ==========")
    print(f"Fixed RRF_K: {RRF_K}")
    print(f"Final result limit: {FINAL_RESULT_LIMIT}")

    for candidate_depth in CANDIDATE_DEPTHS:
        print(
            f"\nRunning experiment with candidate_limit = {candidate_depth}"
        )

        metrics = evaluate_retrieval(
            candidate_limit=candidate_depth
        )

        if metrics is not None:
            experiment_results.append(metrics)

            print(f"Precision@5: {metrics['precision']:.2f}")
            print(f"Recall@5:    {metrics['recall']:.2f}")
            print(f"MRR:         {metrics['mrr']:.2f}")

    print("\n========== FINAL COMPARISON ==========")

    print(
        f"{'Candidates':<15}"
        f"{'Precision@5':<15}"
        f"{'Recall@5':<15}"
        f"{'MRR':<10}"
    )

    print("-" * 55)

    for result in experiment_results:
        print(
            f"{result['candidate_limit']:<15}"
            f"{result['precision']:<15.2f}"
            f"{result['recall']:<15.2f}"
            f"{result['mrr']:<10.2f}"
        )

    # Save experiment results

    output_path = Path(
        "data/evaluations/candidate_depth_tuning_results.json"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    experiment_data = {
        "experiment_name": "Candidate Depth Tuning",
        "experiment_date": datetime.now(timezone.utc).isoformat(),
        "rrf_k": RRF_K,
        "final_result_limit": FINAL_RESULT_LIMIT,
        "candidate_depths_tested": CANDIDATE_DEPTHS,
        "results": experiment_results
    }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(experiment_data, file, indent=4)

    print(f"\nExperiment results saved to: {output_path}")


if __name__ == "__main__":
    run_candidate_depth_experiments()
