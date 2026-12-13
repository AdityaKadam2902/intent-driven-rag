"""
Information-retrieval evaluation metrics: Recall@K, MRR@K, NDCG@K.
"""
import math


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str] | list[str], k: int = 5) -> float:
    rel = set(relevant_ids)
    if not rel:
        return 1.0
    top = set(retrieved_ids[:k])
    return len(top & rel) / len(rel)


def hit_at_k(retrieved_ids: list[str], relevant_ids: set[str] | list[str], k: int = 5) -> float:
    rel = set(relevant_ids)
    if not rel:
        return 1.0
    return 1.0 if any(rid in rel for rid in retrieved_ids[:k]) else 0.0


def mrr_at_k(retrieved_ids: list[str], relevant_ids: set[str] | list[str], k: int = 5) -> float:
    rel = set(relevant_ids)
    if not rel:
        return 1.0
    for idx, rid in enumerate(retrieved_ids[:k], start=1):
        if rid in rel:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str] | list[str], k: int = 5) -> float:
    rel = set(relevant_ids)
    if not rel:
        return 1.0
    dcg = 0.0
    for idx, rid in enumerate(retrieved_ids[:k], start=1):
        if rid in rel:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0
