"""
================================================================================
 PIPELINE CONTROLLER - AUTOMATED CTI LABELING REPRODUCIBILITY
================================================================================
 Master script to orchestrate and execute reproducibility runs for:
 - Filtering Pipeline (L1)
 - Prompt Architecture Evolution (L2)
 - Task Prompt Construction (L3)
 - Retrieved Exemplars Scaling (L4)
 - Retrieval Mechanism & Similarity Sensitivity (L5)
 - Benchmark Agreement Evaluation (Metrics & Tables)
================================================================================
"""

import os
import sys
import json
import argparse
import pandas as pd
import numpy as np

# Local configuration
from config import PipelineConfig
from llm_helper import LMStudioProvider, LLMHelper
from evaluation.evaluator import evaluate_predictions

# Experiment modules
from experiments.exp1_filtering import run_filtering_pipeline
from experiments.exp2_prompt_architecture import run_prompt_architecture_experiment
from experiments.exp3_task_prompt import run_task_prompt_experiment
from experiments.exp4_exemplar_scaling import run_exemplar_scaling_experiment
from experiments.exp5_retrieval_mechanism import run_retrieval_mechanism_experiment

def load_data(config: PipelineConfig):
    with open(config.get_messages_path(), "r", encoding="utf-8") as f:
        messages = json.load(f)
    with open(config.get_exemplar_pool_path(), "r", encoding="utf-8") as f:
        exemplars = json.load(f)
    with open(config.get_ground_truth_path(), "r", encoding="utf-8") as f:
        ground_truth = json.load(f)
    gt_df = pd.DataFrame(ground_truth)
    return messages, exemplars, gt_df

def compute_mock_or_real_embeddings(texts: list, config: PipelineConfig):
    """
    Computes text embeddings using jina-embeddings-v3 if available,
    otherwise generates deterministic mock vectors for testing.
    """
    try:
        from sentence_transformers import SentenceTransformer
        print(f"[*] Loading embedding model: {config.embedding_model_id}...")
        model = SentenceTransformer(
            config.embedding_model_id,
            trust_remote_code=config.embedding_trust_remote_code
        )
        embeddings = model.encode(texts, convert_to_numpy=True)
        return embeddings
    except Exception as e:
        print(f"[!] Warning: SentenceTransformers/Jina could not be initialized ({e}). Using deterministic mock vectors.")
        # Produce fixed dimension 1024 mock vectors
        np.random.seed(42)
        return np.random.randn(len(texts), 1024).astype(np.float32)

def main():
    parser = argparse.ArgumentParser(description="Reproduce Automated CTI Labeling Experiments")
    parser.add_argument("--experiment", type=str, default="all",
                        choices=["all", "filtering", "prompt_arch", "task_prompt", "scaling", "retrieval", "eval_only"],
                        help="Which experiment stage to run")
    args = parser.parse_args()

    config = PipelineConfig()
    config.ensure_directories()

    print("================================================================================")
    print(" AUTOMATED CTI LABELING FROM TELEGRAM: REPRODUCIBILITY CONTROLLER")
    print("================================================================================")
    print(f"[*] Experiment Selection: {args.experiment}")
    print(f"[*] Target LLM: {config.llm_model} via LM Studio ({config.llm_base_url})")
    print(f"[*] Embedding Model: {config.embedding_model_id}")
    print(f"[*] Core Attributes: {len(config.target_attributes)}")
    print("================================================================================")

    # Initialize Live LM Studio Provider
    try:
        from openai import OpenAI
        client = OpenAI(base_url=config.llm_base_url, api_key=config.llm_api_key)
        llm_provider = LMStudioProvider(client=client, model_name=config.llm_model)
        print("[*] Initialized LM Studio API client.")
    except Exception as e:
        print(f"[!] Warning: Could not initialize OpenAI client ({e}).")
        raise e

    messages, exemplars, gt_df = load_data(config)
    print(f"[*] Loaded {len(messages)} sample target messages, {len(exemplars)} exemplar pool records.")

    # 1. EXP 1: Filtering (L1)
    if args.experiment in ["all", "filtering"]:
        print("\n--- Running Experiment 1: Heuristic Pre-Filtering (L1) ---")
        raw_df = pd.DataFrame(messages)
        res_filter = run_filtering_pipeline(raw_df)
        print(f"Waterfall summary: {json.dumps(res_filter['waterfall_stats'], indent=2)}")

    # Embeddings for RAG stages
    if args.experiment in ["all", "task_prompt", "scaling", "retrieval"]:
        target_texts = [m["text"] for m in messages]
        pool_texts = [m["text"] for m in exemplars]
        target_embs = compute_mock_or_real_embeddings(target_texts, config)
        pool_embs = compute_mock_or_real_embeddings(pool_texts, config)

    # 2. EXP 2: Prompt Architecture (L2)
    if args.experiment in ["all", "prompt_arch"]:
        print("\n--- Running Experiment 2: Prompt Architecture Evolution (L2) ---")
        prompt_res = run_prompt_architecture_experiment(messages, llm_provider, config.prompts_dir, versions=["prompt_v0", "prompt_v6"])
        for v, df_res in prompt_res.items():
            metrics = evaluate_predictions(df_res, gt_df)
            print(f"[{v}] Kappa Avg: {metrics.get('kappa_avg', 0.0):.3f}")

    # 3. EXP 3: Task Prompt Construction (L3)
    if args.experiment in ["all", "task_prompt"]:
        print("\n--- Running Experiment 3: Task Prompt Constructions Xa-Xe (L3) ---")
        df_xc = run_task_prompt_experiment(messages, target_embs, exemplars, pool_embs, llm_provider, config.prompts_dir, method="Xc")
        metrics_xc = evaluate_predictions(df_xc, gt_df)
        print(f"[Method Xc] Kappa Avg: {metrics_xc.get('kappa_avg', 0.0):.3f}, Category Kappa: {metrics_xc['relevance_metrics']['cohen_kappa']:.3f}")

    # 4. EXP 4: Exemplar Scaling (L4)
    if args.experiment in ["all", "scaling"]:
        print("\n--- Running Experiment 4: Retrieved Exemplars Scaling (L4) ---")
        scaling_res = run_exemplar_scaling_experiment(messages, target_embs, exemplars, pool_embs, llm_provider, config.prompts_dir, n_values=[0, 1, 3])
        for n, df_n in scaling_res.items():
            metrics = evaluate_predictions(df_n, gt_df)
            print(f"[n={n}] Kappa Avg: {metrics.get('kappa_avg', 0.0):.3f}, Mean Latency: {df_n['latency_seconds'].mean():.2f}s")

    # 5. EXP 5: Retrieval Mechanism (L5)
    if args.experiment in ["all", "retrieval"]:
        print("\n--- Running Experiment 5: Retrieval Mechanism Sensitivity (L5) ---")
        df_mmr = run_retrieval_mechanism_experiment(messages, target_embs, exemplars, pool_embs, llm_provider, config.prompts_dir, variant="mmr")
        metrics_mmr = evaluate_predictions(df_mmr, gt_df)
        print(f"[MMR (lambda=0.6)] Kappa Avg: {metrics_mmr.get('kappa_avg', 0.0):.3f}")

    print("\n[+] All requested experiments completed successfully.")

if __name__ == "__main__":
    main()
