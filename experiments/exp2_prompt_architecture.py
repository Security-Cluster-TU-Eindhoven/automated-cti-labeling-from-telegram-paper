"""
================================================================================
 EXPERIMENT 2: PROMPT ARCHITECTURE ITERATION (L2)
================================================================================
 Evaluates zero-shot prompt versions V0 through V7 against manual annotations
 (Section 3.2, Figure 3, Appendix D).
================================================================================
"""

import os
import json
from typing import Dict, Any, List
import pandas as pd
from jsons_pipeline import json_schema_labels

PROMPT_VERSIONS = ["prompt_v0", "prompt_v1", "prompt_v2", "prompt_v3", "prompt_v4", "prompt_v5", "prompt_v6", "prompt_v7"]

def load_prompt_version(prompts_dir: str, version_name: str) -> str:
    path = os.path.join(prompts_dir, f"{version_name}.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Prompt template {path} not found.")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def run_prompt_architecture_experiment(
    messages: List[Dict[str, Any]],
    llm_provider,
    prompts_dir: str,
    versions: List[str] = PROMPT_VERSIONS
) -> Dict[str, pd.DataFrame]:
    """
    Runs classification for each message across the specified prompt versions.
    """
    results_by_version = {}

    for version in versions:
        print(f"[*] Running Prompt Architecture Evaluation: {version}...")
        system_prompt = load_prompt_version(prompts_dir, version)
        records = []

        for msg in messages:
            msg_id = msg.get("message_id")
            text = msg.get("text", "")

            user_text = f'The message to label:\n"{text}"'
            parsed_json, tokens, source, err = llm_provider.generate(
                system_text=system_prompt,
                user_text=user_text,
                schema=json_schema_labels
            )

            record = {"message_id": msg_id, "error": err}
            if isinstance(parsed_json, dict):
                for k, v in parsed_json.items():
                    record[k] = v
            records.append(record)

        results_by_version[version] = pd.DataFrame(records)

    return results_by_version
