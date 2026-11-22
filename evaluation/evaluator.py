"""
================================================================================
 EVALUATION RUNNER: REPRODUCE BENCHMARK METRICS
================================================================================
 Computes:
 1. Relevance classification metrics (Table 1, 2, 3):
    - Raw Agreement
    - Binary Cohen's Kappa + 95% Confidence Interval
    - Precision, Recall, Specificity
 2. Attribute-level classification agreement (Figure 3, 4, 5, 8):
    - Multi-hot vector transformation across attribute vocabularies
    - Pooled Cohen's Kappa per attribute
    - Taxonomy agreement score: kappa_avg (macro-average across attributes)
================================================================================
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Set

ATTRIBUTES = [
    "CATEGORY",
    "SUPPLY_MODE",
    "TOOL_TYPE",
    "DIGITAL_INFRASTRUCTURE",
    "DATA",
    "ACCOUNT_TYPE",
    "MAIN_CAPABILITY"
]

def compute_binary_cohen_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes Cohen's Kappa for 1D binary vectors."""
    n = len(y_true)
    if n == 0:
        return 0.0
    p_o = np.mean(y_true == y_pred)
    # Expected agreement
    p_true_1 = np.mean(y_true == 1)
    p_pred_1 = np.mean(y_pred == 1)
    p_true_0 = 1.0 - p_true_1
    p_pred_0 = 1.0 - p_pred_1
    p_e = (p_true_1 * p_pred_1) + (p_true_0 * p_pred_0)

    if np.isclose(1.0 - p_e, 0.0):
        return 1.0 if np.array_equal(y_true, y_pred) else 0.0
    return float((p_o - p_e) / (1.0 - p_e))

def calculate_relevance_metrics(y_true_binary: np.ndarray, y_pred_binary: np.ndarray) -> Dict[str, float]:
    """
    Computes Raw Agreement, Cohen's Kappa, Precision, Recall, Specificity
    for binary relevance (RELEVANT vs NOT_RELEVANT).
    """
    n = len(y_true_binary)
    if n == 0:
        return {"raw_agreement": 0.0, "cohen_kappa": 0.0, "precision": 0.0, "recall": 0.0, "specificity": 0.0}

    tp = int(np.sum((y_true_binary == 1) & (y_pred_binary == 1)))
    tn = int(np.sum((y_true_binary == 0) & (y_pred_binary == 0)))
    fp = int(np.sum((y_true_binary == 0) & (y_pred_binary == 1)))
    fn = int(np.sum((y_true_binary == 1) & (y_pred_binary == 0)))

    raw_agr = (tp + tn) / n
    kappa = compute_binary_cohen_kappa(y_true_binary, y_pred_binary)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "raw_agreement": raw_agr,
        "cohen_kappa": kappa,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }

def multi_label_binarize(data_list: List[List[str]], vocabulary: List[str]) -> np.ndarray:
    """Transforms a list of label collections into multi-hot binary vectors."""
    vocab_to_idx = {v: i for i, v in enumerate(vocabulary)}
    matrix = np.zeros((len(data_list), len(vocabulary)), dtype=np.int32)
    for row_idx, labels in enumerate(data_list):
        for label in labels:
            if label in vocab_to_idx:
                matrix[row_idx, vocab_to_idx[label]] = 1
    return matrix

def calculate_pooled_cohen_kappa(y_true_list: List[List[str]], y_pred_list: List[List[str]]) -> float:
    """
    Transforms multi-label assignments into multi-hot binary vectors across
    the attribute's vocabulary, pools them across messages, and calculates Cohen's kappa.
    """
    # Build pooled vocabulary
    vocab_set: Set[str] = set()
    for row in y_true_list:
        vocab_set.update(row)
    for row in y_pred_list:
        vocab_set.update(row)
    vocab = sorted(list(vocab_set))

    if not vocab:
        return 1.0

    y_true_bin = multi_label_binarize(y_true_list, vocab)
    y_pred_bin = multi_label_binarize(y_pred_list, vocab)

    flat_true = y_true_bin.flatten()
    flat_pred = y_pred_bin.flatten()

    return compute_binary_cohen_kappa(flat_true, flat_pred)

def evaluate_predictions(pred_df: pd.DataFrame, gt_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Evaluates prediction DataFrame against Ground Truth DataFrame.
    Returns relevance metrics and pooled kappa for each attribute + kappa_avg.
    """
    merged = pd.merge(pred_df, gt_df, on="message_id", suffixes=("_pred", "_gt"))
    if merged.empty:
        return {"error": "No overlapping message_ids between predictions and ground truth."}

    # 1. Relevance evaluation (CATEGORY != NOT_RELEVANT)
    def is_rel(val):
        if isinstance(val, list):
            return 0 if "NOT_RELEVANT" in val else 1
        return 0 if val == "NOT_RELEVANT" else 1

    y_true_rel = merged["CATEGORY_gt"].apply(is_rel).values
    y_pred_rel = merged["CATEGORY_pred"].apply(is_rel).values
    rel_metrics = calculate_relevance_metrics(y_true_rel, y_pred_rel)

    # 2. Attribute evaluation on relevant messages
    rel_mask = (y_true_rel == 1)
    relevant_merged = merged[rel_mask]

    attribute_kappas = {}
    for attr in ATTRIBUTES:
        gt_col = f"{attr}_gt"
        pred_col = f"{attr}_pred"
        if gt_col not in relevant_merged.columns or pred_col not in relevant_merged.columns:
            continue

        def to_list(x):
            if isinstance(x, list):
                return [str(i) for i in x]
            if pd.isna(x):
                return ["NONE"]
            return [str(x)]

        y_t = [to_list(v) for v in relevant_merged[gt_col]]
        y_p = [to_list(v) for v in relevant_merged[pred_col]]
        kappa_val = calculate_pooled_cohen_kappa(y_t, y_p)
        attribute_kappas[attr] = kappa_val

    # Macro-average kappa_avg
    valid_kappas = [v for v in attribute_kappas.values() if not np.isnan(v)]
    kappa_avg = float(np.mean(valid_kappas)) if valid_kappas else 0.0

    return {
        "n_evaluated": len(merged),
        "n_relevant": int(np.sum(y_true_rel)),
        "relevance_metrics": rel_metrics,
        "attribute_pooled_kappas": attribute_kappas,
        "kappa_avg": kappa_avg
    }

if __name__ == "__main__":
    import os
    import json
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    gt_path = os.path.join(data_dir, "ground_truth_sample.json")
    if os.path.exists(gt_path):
        with open(gt_path, "r", encoding="utf-8") as f:
            sample_gt = json.load(f)
        df_gt = pd.DataFrame(sample_gt)
        print("[*] Evaluating sample reference annotations against themselves (Self-agreement test)...")
        res = evaluate_predictions(df_gt, df_gt)
        print(f"Evaluated: {res['n_evaluated']} messages")
        print(f"Relevance Raw Agreement: {res['relevance_metrics']['raw_agreement']:.3f}")
        print(f"Relevance Cohen's Kappa: {res['relevance_metrics']['cohen_kappa']:.3f}")
        print(f"Taxonomy Agreement Score (kappa_avg): {res['kappa_avg']:.3f}")
        for attr, k_val in res['attribute_pooled_kappas'].items():
            print(f"  - {attr}: {k_val:.3f}")
