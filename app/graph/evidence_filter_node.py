
from app.graph.state import ResearchState


def evidence_filter_node(state: ResearchState) -> dict:
    """
    Filter low-confidence and duplicate evidence.
    """

    evidence_list = state.get("evidence", [])

    filtered_evidence = []
    seen_evidence = set()

    rejected_count = 0
    duplicate_count = 0

    for item in evidence_list:

        # Step 1: Confidence check
        confidence = item.get("confidence", 0)

        if confidence < 0.5:
            rejected_count += 1
            continue

        # Step 2: Duplicate check
        unique_key = (
            item.get("source_url", ""),
            item.get("claim", ""),
            item.get("supporting_text", "")
        )

        if unique_key in seen_evidence:
            duplicate_count += 1
            continue

        seen_evidence.add(unique_key)
        filtered_evidence.append(item)

    print("\nEvidence Filter Node Started...")
    print(f"Original Evidence: {len(evidence_list)}")
    print(f"Rejected (Low Confidence): {rejected_count}")
    print(f"Duplicates Removed: {duplicate_count}")
    print(f"Filtered Evidence: {len(filtered_evidence)}")

    return {
        "filtered_evidence": filtered_evidence,
        "status": "evidence_filter_completed"
    }
