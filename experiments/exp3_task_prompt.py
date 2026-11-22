"""
================================================================================
 EXPERIMENT 3: TASK PROMPT CONSTRUCTIONS (Xa - Xe) (L3)
================================================================================
 Evaluates the five task prompt constructions described in Section 3.3 & Table 1:
 - Xa: Sequential Stateless (separate request per attribute, no history)
 - Xb: Sequential Stateful (separate request per attribute with prior labels)
 - Xc: Unified Category-Diverse (single request, all attributes, category diversity)
 - Xd: Sequential Dynamic (separate retrieval per attribute under attribute diversity)
 - Xe: Unified Globally Diverse (candidate neighbors differ in Category and >= 2 other attributes)
================================================================================
"""

import os
import json
import time
from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Numpy cosine similarity matching sklearn."""
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return np.dot(a_norm, b_norm.T)

from jsons_pipeline import (
    json_schema_labels,
    json_schema_category,
    json_schema_supply_mode,
    json_schema_data,
    json_schema_account_type,
    json_schema_tool_type,
    json_schema_digital_infrastructure,
    json_schema_capabilities
)

SEQUENTIAL_ATTRIBUTES = [
    "CATEGORY",
    "SUPPLY_MODE",
    "DATA",
    "ACCOUNT_TYPE",
    "TOOL_TYPE",
    "DIGITAL_INFRASTRUCTURE",
    "MAIN_CAPABILITY"
]

ATTR_SCHEMA_MAP = {
    "CATEGORY": json_schema_category,
    "SUPPLY_MODE": json_schema_supply_mode,
    "DATA": json_schema_data,
    "ACCOUNT_TYPE": json_schema_account_type,
    "TOOL_TYPE": json_schema_tool_type,
    "DIGITAL_INFRASTRUCTURE": json_schema_digital_infrastructure,
    "MAIN_CAPABILITY": json_schema_capabilities
}

ATTR_PROMPT_MAP = {
    "CATEGORY": "prompt_category.txt",
    "SUPPLY_MODE": "prompt_supply_mode.txt",
    "DATA": "prompt_data.txt",
    "ACCOUNT_TYPE": "prompt_account_type.txt",
    "TOOL_TYPE": "prompt_tool_type.txt",
    "DIGITAL_INFRASTRUCTURE": "prompt_digital_infrastructure.txt",
    "MAIN_CAPABILITY": "prompt_capabilities.txt"
}

def retrieve_category_diverse_neighbors(
    target_emb: np.ndarray,
    pool_embs: np.ndarray,
    pool_data: List[Dict[str, Any]],
    k: int = 3
) -> List[Dict[str, Any]]:
    sims = cosine_similarity(target_emb.reshape(1, -1), pool_embs)[0]
    sorted_idx = np.argsort(-sims)
    selected = []
    seen = set()

    for idx in sorted_idx:
        cand = pool_data[idx]
        cats = tuple(sorted(cand.get("labels", {}).get("CATEGORY", [])))
        if cats not in seen:
            seen.add(cats)
            selected.append(cand)
        if len(selected) >= k:
            break
    return selected

def retrieve_attribute_diverse_neighbors(
    target_emb: np.ndarray,
    pool_embs: np.ndarray,
    pool_data: List[Dict[str, Any]],
    attr_key: str,
    k: int = 3
) -> List[Dict[str, Any]]:
    sims = cosine_similarity(target_emb.reshape(1, -1), pool_embs)[0]
    sorted_idx = np.argsort(-sims)
    selected = []
    seen = set()

    for idx in sorted_idx:
        cand = pool_data[idx]
        lbl = cand.get("labels", {}).get(attr_key, [])
        lbl_key = tuple(sorted(lbl)) if isinstance(lbl, list) else str(lbl)
        if lbl_key not in seen:
            seen.add(lbl_key)
            selected.append(cand)
        if len(selected) >= k:
            break
    return selected

def retrieve_globally_diverse_neighbors(
    target_emb: np.ndarray,
    pool_embs: np.ndarray,
    pool_data: List[Dict[str, Any]],
    k: int = 3
) -> List[Dict[str, Any]]:
    sims = cosine_similarity(target_emb.reshape(1, -1), pool_embs)[0]
    sorted_idx = np.argsort(-sims)
    selected = []

    for idx in sorted_idx:
        cand = pool_data[idx]
        if not selected:
            selected.append(cand)
            continue

        cand_labels = cand.get("labels", {})
        diff_all = True
        for prev in selected:
            prev_labels = prev.get("labels", {})
            # Must differ in Category
            if prev_labels.get("CATEGORY") == cand_labels.get("CATEGORY"):
                diff_all = False
                break
            # Must differ in at least 2 other attribute labels
            shared_diffs = sum(
                1 for attr in ["SUPPLY_MODE", "TOOL_TYPE", "DIGITAL_INFRASTRUCTURE", "DATA", "ACCOUNT_TYPE", "MAIN_CAPABILITY"]
                if prev_labels.get(attr) != cand_labels.get(attr)
            )
            if shared_diffs < 2:
                diff_all = False
                break

        if diff_all:
            selected.append(cand)
        if len(selected) >= k:
            break

    return selected

def build_unified_rag_block(exemplars: List[Dict[str, Any]]) -> str:
    lines = ["The following reference cases demonstrate how the full taxonomy is applied to textually similar messages. They serve as semantic guides, not absolute templates. Analyze the target message independently.\n"]
    for i, ex in enumerate(exemplars, 1):
        lines.append(f"[Neighbor {i}]: \"{ex['text']}\"")
        lines.append(f"-> Full Taxonomy: {json.dumps(ex.get('labels', {}))}\n")
    return "\n".join(lines).strip()

def build_attr_rag_block(exemplars: List[Dict[str, Any]], attr_key: str) -> str:
    lines = ["The following reference cases demonstrate how the taxonomy is applied to textually similar messages. They serve as semantic guides, not absolute templates. Analyze the target message independently.\n"]
    for i, ex in enumerate(exemplars, 1):
        lbls = ex.get("labels", {})
        val = lbls.get(attr_key, "NONE")
        lines.append(f"[Neighbor {i}]: \"{ex['text']}\"")
        lines.append(f"-> {attr_key}: {json.dumps({attr_key: val})}\n")
    return "\n".join(lines).strip()

def run_task_prompt_experiment(
    target_messages: List[Dict[str, Any]],
    target_embs: np.ndarray,
    pool_messages: List[Dict[str, Any]],
    pool_embs: np.ndarray,
    llm_provider,
    prompts_dir: str,
    method: str = "Xc"
) -> pd.DataFrame:
    """
    Executes one of Xa, Xb, Xc, Xd, Xe matching Section 3.3.
    """
    print(f"[*] Executing Task Construction: Method {method}...")
    records = []
    unified_prompt_base = open(os.path.join(prompts_dir, "prompt_all_attributes.txt"), "r", encoding="utf-8").read()

    for i, msg in enumerate(target_messages):
        t_emb = target_embs[i]
        text = msg["text"]
        mid = msg["message_id"]

        start_time = time.time()

        if method in ["Xc", "Xe"]:
            # Unified request: all 8 attributes predicted in one single call
            if method == "Xe":
                neighbors = retrieve_globally_diverse_neighbors(t_emb, pool_embs, pool_messages, k=3)
            else:
                neighbors = retrieve_category_diverse_neighbors(t_emb, pool_embs, pool_messages, k=3)

            rag_text = build_unified_rag_block(neighbors)
            sys_text = unified_prompt_base + "\n\n" + rag_text
            usr_text = f"Please classify the following message:\n[NEW MESSAGE]: \"{text}\""

            parsed, tok, src, err = llm_provider.generate(
                system_text=sys_text,
                user_text=usr_text,
                schema=json_schema_labels
            )
            elapsed = time.time() - start_time
            rec = {"message_id": mid, "method": method, "latency_seconds": elapsed, "error": err}
            if isinstance(parsed, dict):
                rec.update(parsed)
            records.append(rec)

        elif method in ["Xa", "Xb", "Xd"]:
            # Sequential requests: one call per attribute
            if method == "Xd":
                # Dynamic retrieval per attribute
                neighbors_dict = {
                    attr: retrieve_attribute_diverse_neighbors(t_emb, pool_embs, pool_messages, attr, k=3)
                    for attr in SEQUENTIAL_ATTRIBUTES
                }
            else:
                # Xa / Xb: static neighbors retrieved once per message
                static_neighbors = retrieve_category_diverse_neighbors(t_emb, pool_embs, pool_messages, k=3)
                neighbors_dict = {attr: static_neighbors for attr in SEQUENTIAL_ATTRIBUTES}

            accumulated_state = {}
            rec = {"message_id": mid, "method": method}

            for attr in SEQUENTIAL_ATTRIBUTES:
                # Short circuit if CATEGORY is NOT_RELEVANT
                if attr != "CATEGORY" and "NOT_RELEVANT" in str(rec.get("CATEGORY", [])):
                    rec[attr] = "NONE" if attr == "MAIN_CAPABILITY" else ["NONE"]
                    continue

                p_file = ATTR_PROMPT_MAP[attr]
                p_path = os.path.join(prompts_dir, p_file)
                if not os.path.exists(p_path):
                    continue
                prompt_base = open(p_path, "r", encoding="utf-8").read()
                rag_text = build_attr_rag_block(neighbors_dict[attr], attr)
                sys_text = prompt_base + "\n\n" + rag_text

                # Build user prompt
                if method == "Xb" and accumulated_state:
                    usr_text = (
                        f"BACKGROUND KNOWLEDGE: Prior forensic analysis has established these facts about this message: "
                        f"{json.dumps(accumulated_state)}.\n\n"
                        f"Please classify the following message:\n[NEW MESSAGE]: \"{text}\""
                    )
                else:
                    usr_text = f"Please classify the following message:\n[NEW MESSAGE]: \"{text}\""

                parsed, tok, src, err = llm_provider.generate(sys_text, usr_text, ATTR_SCHEMA_MAP[attr])
                if isinstance(parsed, dict) and attr in parsed:
                    rec[attr] = parsed[attr]
                else:
                    rec[attr] = parsed
                accumulated_state[attr] = rec[attr]

            rec["latency_seconds"] = time.time() - start_time
            records.append(rec)

    return pd.DataFrame(records)
