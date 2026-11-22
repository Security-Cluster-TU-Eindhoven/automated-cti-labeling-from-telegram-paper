"""
================================================================================
 EXPERIMENT 5: RETRIEVAL MECHANISM & SENSITIVITY (L5)
================================================================================
 Evaluates exemplar ordering, MMR diversity, and similarity thresholding tau
 (Section 3.5, Table 3, Figure 8).
================================================================================
"""

import os
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple
from jsons_pipeline import json_schema_labels
from experiments.exp3_task_prompt import build_unified_rag_block

def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Numpy cosine similarity between 1D vector a and 2D matrix b."""
    a_norm = a / (np.linalg.norm(a) + 1e-12)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return np.dot(b_norm, a_norm)

def calculate_mmr(
    target_emb: np.ndarray,
    pool_embs: np.ndarray,
    pool_data: List[Dict[str, Any]],
    k: int = 3,
    lmbda: float = 0.60
) -> List[Dict[str, Any]]:
    """
    Maximal Marginal Relevance (MMR) balances relevance to query with diversity among results.
    Argmax [lambda * Sim(q, di) - (1 - lambda) * max_dj Sim(di, dj)]
    """
    target_sims = cosine_similarity_matrix(target_emb, pool_embs)
    selected_indices = []
    candidate_indices = list(range(len(pool_data)))

    # First item is highest similarity
    first_idx = int(np.argmax(target_sims))
    selected_indices.append(first_idx)
    candidate_indices.remove(first_idx)

    # Pre-normalize pool embeddings
    p_norms = pool_embs / (np.linalg.norm(pool_embs, axis=1, keepdims=True) + 1e-12)

    while len(selected_indices) < k and candidate_indices:
        best_score = -float("inf")
        best_idx = None

        for c_idx in candidate_indices:
            sim_to_query = target_sims[c_idx]
            # Max similarity to already selected
            inter_sims = np.dot(p_norms[selected_indices], p_norms[c_idx])
            max_inter_sim = np.max(inter_sims)

            mmr_score = lmbda * sim_to_query - (1 - lmbda) * max_inter_sim
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = c_idx

        if best_idx is not None:
            selected_indices.append(best_idx)
            candidate_indices.remove(best_idx)
        else:
            break

    return [pool_data[i] for i in selected_indices]

def retrieve_with_threshold(
    target_emb: np.ndarray,
    pool_embs: np.ndarray,
    pool_data: List[Dict[str, Any]],
    tau: float = 0.60,
    scope: str = "primary",
    k: int = 3
) -> Tuple[List[Dict[str, Any]], bool]:
    """
    Retrieves top-k neighbors filtered by threshold tau.
    scope:
      - 'primary': primary neighbor must have sim >= tau
      - 'primary_secondary': top 2 must have sim >= tau
      - 'strict_all': all k must have sim >= tau
    Returns: (neighbors, is_covered)
    """
    sims = cosine_similarity_matrix(target_emb, pool_embs)
    sorted_idx = np.argsort(-sims)

    neighbors = []
    for idx in sorted_idx[:k]:
        neighbors.append((pool_data[idx], float(sims[idx])))

    if len(neighbors) < k:
        return [n[0] for n in neighbors], False

    if scope == "primary":
        passed = neighbors[0][1] >= tau
    elif scope == "primary_secondary":
        passed = (neighbors[0][1] >= tau) and (neighbors[1][1] >= tau)
    elif scope == "strict_all":
        passed = all(n[1] >= tau for n in neighbors)
    else:
        passed = True

    return [n[0] for n in neighbors], passed

def run_retrieval_mechanism_experiment(
    target_messages: List[Dict[str, Any]],
    target_embs: np.ndarray,
    pool_messages: List[Dict[str, Any]],
    pool_embs: np.ndarray,
    llm_provider,
    prompts_dir: str,
    configuration_type: str = "ordering",  # "ordering" or "threshold"
    variant: str = "descending"            # "descending", "reorder_213", "reorder_231", "mmr", "tau_0.60", etc.
) -> pd.DataFrame:
    """
    Executes ordering sensitivity or similarity threshold experiments.
    """
    unified_prompt_base = open(os.path.join(prompts_dir, "prompt_all_attributes.txt"), "r", encoding="utf-8").read()
    records = []

    for i, msg in enumerate(target_messages):
        t_emb = target_embs[i]
        text = msg["text"]
        mid = msg["message_id"]

        is_covered = True
        if variant == "mmr":
            neighbors = calculate_mmr(t_emb, pool_embs, pool_messages, k=3, lmbda=0.60)
        elif variant == "reorder_213":
            sims = cosine_similarity_matrix(t_emb, pool_embs)
            top3 = [pool_messages[j] for j in np.argsort(-sims)[:3]]
            neighbors = [top3[1], top3[0], top3[2]] if len(top3) == 3 else top3
        elif variant == "reorder_231":
            sims = cosine_similarity_matrix(t_emb, pool_embs)
            top3 = [pool_messages[j] for j in np.argsort(-sims)[:3]]
            neighbors = [top3[1], top3[2], top3[0]] if len(top3) == 3 else top3
        elif variant.startswith("tau_"):
            tau_val = float(variant.split("_")[1])
            neighbors, is_covered = retrieve_with_threshold(t_emb, pool_embs, pool_messages, tau=tau_val, scope="primary", k=3)
        else:
            # Baseline descending 1-2-3
            sims = cosine_similarity_matrix(t_emb, pool_embs)
            neighbors = [pool_messages[j] for j in np.argsort(-sims)[:3]]

        rag_text = build_unified_rag_block(neighbors)
        sys_text = unified_prompt_base + "\n\n" + rag_text
        user_text = f"Please classify the following message:\n[NEW MESSAGE]: \"{text}\""

        parsed, tok, src, err = llm_provider.generate(
            system_text=sys_text,
            user_text=user_text,
            schema=json_schema_labels
        )
        rec = {"message_id": mid, "variant": variant, "is_covered": is_covered, "error": err}
        if isinstance(parsed, dict):
            rec.update(parsed)
        records.append(rec)

    return pd.DataFrame(records)
