"""
================================================================================
 EXPERIMENT 4: RETRIEVED EXEMPLARS SCALING (L4)
================================================================================
 Evaluates performance across neighborhood sizes n in [0, 1, 2, 3, 4, 5, 6]
 (Section 3.4, Table 2, Figure 5, Figure 7).
================================================================================
"""

import os
import time
import pandas as pd
import numpy as np
from typing import List, Dict, Any
from jsons_pipeline import json_schema_labels
from experiments.exp3_task_prompt import retrieve_category_diverse_neighbors, build_unified_rag_block

def run_exemplar_scaling_experiment(
    target_messages: List[Dict[str, Any]],
    target_embs: np.ndarray,
    pool_messages: List[Dict[str, Any]],
    pool_embs: np.ndarray,
    llm_provider,
    prompts_dir: str,
    n_values: List[int] = [0, 1, 2, 3, 4, 5, 6]
) -> Dict[int, pd.DataFrame]:
    """
    Evaluates n = 0 (zero-shot) through n = 6 retrieved exemplars.
    Tracks execution latency and output labels per configuration.
    """
    unified_prompt = open(os.path.join(prompts_dir, "prompt_all_attributes.txt"), "r", encoding="utf-8").read()
    results_by_n = {}

    for n in n_values:
        print(f"[*] Running Exemplar Scaling with n={n}...")
        records = []

        for i, msg in enumerate(target_messages):
            t_emb = target_embs[i]
            text = msg["text"]
            mid = msg["message_id"]

            t0 = time.time()
            if n == 0:
                user_text = f'The message to label:\n"{text}"'
            else:
                neighbors = retrieve_category_diverse_neighbors(t_emb, pool_embs, pool_messages, k=n)
                ex_block = build_unified_rag_block(neighbors)
                user_text = f'{ex_block}\n\nPlease classify the following message:\n[NEW MESSAGE]: "{text}"'

            parsed, tok, src, err = llm_provider.generate(
                system_text=unified_prompt,
                user_text=user_text,
                schema=json_schema_labels
            )
            elapsed = time.time() - t0

            rec = {"message_id": mid, "n_exemplars": n, "latency_seconds": elapsed, "error": err}
            if isinstance(parsed, dict):
                rec.update(parsed)
            records.append(rec)

        results_by_n[n] = pd.DataFrame(records)

    return results_by_n
