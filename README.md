# Automated CTI Labeling from Telegram: Six Lessons Learned

This repository provides the official implementation and artifact replication code for the paper:
> **Automated CTI Labeling from Telegram: Six Lessons Learned**  
> *Lora Šimić, Susanne Wulz, Emmanuele Zambon, Luca Allodi*  
> Eindhoven University of Technology (TU/e)  
> Presented at the **19th Cyber Security Experimentation and Test Workshop (CSET '26)**, co-located with ACSAC 2026.  
> [https://cset26.isi.edu/program.html](https://cset26.isi.edu/program.html)

---

## Overview & Repository Scope

This repository provides the self-contained code required to reproduce the paper's findings across six key lessons:
1. **L1: Heuristic Pre-Filtering**: Deduplication, moderation alert suppression, normalization, and language identification cutting repetitive volume by >95%.
2. **L2: Prompt Architecture Evolution**: Iterative evaluation of prompt variants (V0 to V7) with explicit decision boundaries.
3. **L3: Task Prompt Construction**: Evaluating unified vs. sequential attribute labeling architectures (Xa through Xe).
4. **L4: Retrieved Exemplars Scaling**: Examining RAG scaling behavior across neighborhood sizes ($n=0$ to $n=6$).
5. **L5: Retrieval Mechanism Sensitivity**: Evaluating presentation order (1-2-3, 2-1-3, 2-3-1), MMR diversity ($\lambda = 0.6$), and similarity thresholds ($\tau$).
6. **L6: Evaluation & Metrics**: Computing Pooled Cohen's Kappa, Macro-averaged Agreement ($\kappa_{avg}$), and binary relevance metrics.

---

## Repository Structure

```text
├── config.py                     # Master configuration (paths, model weights, RAG hyperparameters)
├── controller.py                 # Central orchestrator to run all reproducibility experiments
├── jsons_pipeline.py             # Strict JSON Schemas enforcing closed vocabulary taxonomy
├── llm_helper.py                 # Local LM Studio client interface & JSON schema validation
├── requirements.txt              # Minimal pinned dependencies
│
├── data/                         # Evaluation samples and demonstration pools
│   ├── messages_sample.json      # Sample evaluation cohort messages (from Section 3.6)
│   ├── exemplar_pool_sample.json # Neighbor retrieval candidate pool (from Appendix D)
│   └── ground_truth_sample.json  # Reference annotations for evaluation
│
├── prompts/                      # System prompts and prompt evolution templates
│   ├── prompt_v0.txt - prompt_v7.txt # Prompt architecture evolution (L2, Appendix D)
│   ├── prompt_all_attributes.txt     # Unified task prompt (Xc, Xe)
│   └── prompt_[attribute].txt        # Attribute-specific sequential prompts (Xa, Xb, Xd)
│
├── experiments/                  # Modular experiment implementations
│   ├── exp1_filtering.py         # 6-stage filtering pipeline (L1)
│   ├── exp2_prompt_architecture.py # Prompt evolution test runner (L2)
│   ├── exp3_task_prompt.py       # Methods Xa - Xe runner (L3)
│   ├── exp4_exemplar_scaling.py  # Neighborhood scaling runner n=0..6 (L4)
│   ├── exp5_retrieval_mechanism.py # MMR, ordering, and similarity threshold runner (L5)
│   └── supplementary_minhash_clustering.py # Optional near-duplicate MinHash LSH pipeline (Appendix A.4)
│
└── evaluation/                   # Statistical evaluation scripts
    ├── evaluator.py              # Pooled Cohen's Kappa, kappa_avg, precision, recall, specificity
    └── metrics.py                # Core matrix & multi-hot vectorized metric calculators
```

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Security-Cluster-TU-Eindhoven/automated-cti-labeling-from-telegram-paper.git
   cd automated-cti-labeling-from-telegram-paper
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables (connecting to LM Studio):**
   Copy the example environment template:
   ```bash
   cp .env.example .env  # On Windows: copy .env.example .env
   ```
   By default, the pipeline connects to LM Studio on `http://localhost:1234/v1`. If your LM Studio server runs on a different port, host, or machine, specify it in `.env`:
   ```bash
   LM_STUDIO_URL=http://localhost:1234/v1
   LM_STUDIO_API_KEY=lm-studio
   LM_STUDIO_MODEL=gemma-3-12b-it
   EMBEDDING_DEVICE=cuda  # set to 'cpu' if no dedicated GPU is available
   ```

---

## Local Model Inference Setup (LM Studio)

As described in the paper (Section 3, Table 8 & Table 9), local inference was performed using **LM Studio**:
* **Primary LLM**: `gemma-3-12b-it` (quantization `Q4_K_M.gguf`, 8.15 GB)
* **Embedding Model**: `jinaai/jina-embeddings-v3` (570M parameters, float32)
* **Context Length**: 10,000 tokens
* **GPU Layer Offload**: 34 layers (full layer offload onto 8 GB VRAM)
* **Sampling Parameters**: Temperature = 0.16, Seed = 843, Top-K = 40, Top-P = 0.95, Min-P = 0.05, Repetition Penalty = 1.1

### Key Architectural & Inference Mechanics
JSON Schema enforcement is mandatory to eliminate taxonomic hallucinations and ensure outputs strictly follow the closed codebook without extra preamble text. Additionally, reloading the model or resetting the context state between message batches clears CUDA key-value cache memory, preventing GPU VRAM bloat and memory fragmentation during large-scale runs.

---

## Reproducing the Experiments

Once your local LM Studio instance is running with `gemma-3-12b-it` loaded on your machine, you can execute the pipeline via `controller.py`:

### Run All Experiments
```bash
python controller.py --experiment all
```

### Run Specific Experiment Stages Individually
* **Pre-Filtering (L1)**:
  ```bash
  python controller.py --experiment filtering
  ```
* **Prompt Architecture Evolution (L2)**:
  ```bash
  python controller.py --experiment prompt_arch
  ```
* **Task Prompt Constructions Xa–Xe (L3)**:
  ```bash
  python controller.py --experiment task_prompt
  ```
* **Exemplar Scaling $n=0..6$ (L4)**:
  ```bash
  python controller.py --experiment scaling
  ```
* **Retrieval Mechanism & Similarity Thresholds (L5)**:
  ```bash
  python controller.py --experiment retrieval
  ```

### Optional Supplementary: Near-Duplicate MinHash Clustering
As discussed in **Appendix A.4**, an additional preprocessing step using 3-word shingles and MinHash LSH was investigated to detect modified broadcast duplicates (e.g., identical advertisements with different contact handles), but was excluded from the main pipeline due to computational cost. To test and explore this routine independently:

```bash
python experiments/supplementary_minhash_clustering.py
```

---

## Evaluation & Metrics

The evaluation module (`evaluation/evaluator.py`) faithfully reproduces the methodology defined in Section 3:
* **Relevance Classification**: Evaluated on the binary distinction (Relevant vs. Not Relevant) using raw agreement, Cohen's $\kappa$ (with 95% confidence intervals), precision, recall, and specificity.
* **Attribute Classification**: Evaluated across relevant messages on the eight core taxonomy attributes using multi-hot **Pooled Cohen's $\kappa$**.
* **Taxonomy Agreement Score ($\kappa_{avg}$)**: Computed as the unweighted macro-average across attribute-level scores.

To evaluate predictions against ground truth independently:
```bash
python -m evaluation.evaluator
```

---

## Ethics & Data Privacy

As stated in the paper (Section 3 and Ethics Statement):
* The underlying research corpus was collected under institutional ERB approval (no. ERB2021MCS1).
* To respect privacy and prevent dissemination of harmful material or illicit credentials, raw Telegram messages containing sensitive personal data (PII) are not distributed. 
* The sample files in `data/` contain exclusively the sanitized, illustrative examples already presented and discussed publicly in the paper text (Section 3.6 and Appendix D).

---

## LLM Usage Statement

The large language models evaluated in this work, Gemma 3, were the subjects of the experiments rather than tools used to conduct them. All models were run locally using LM Studio as part of the experimental system. The methodology, data collection, processing pipeline, cleaning rules, and experimental infrastructure were designed and implemented by the authors, as were all collection, processing, and experiment scripts; the results and conclusions were produced and interpreted by the authors. AI tools were used as supplementary assistance during the research and writing process: brainstorming evaluation procedures and metrics, discussing how metrics could be adapted to the dataset’s characteristics, obtaining code examples for non-standard dataset-specific statistical measures, and surfacing examples in the dataset as starting points for the authors’ own investigation. AI-assisted language and grammar tools were used to improve clarity and grammatical correctness. The underlying content, arguments, methodology, results, and conclusions were written by the authors.

---

## Citation

If you use this code or our findings in your research, please cite:
```bibtex
@inproceedings{simic2026automated,
  title={Automated CTI Labeling from Telegram: Six Lessons Learned},
  author={{\v{S}}imi{\'c}, Lora and Wulz, Susanne and Zambon, Emmanuele and Allodi, Luca},
  booktitle={Proceedings of the 19th Cyber Security Experimentation and Test Workshop (CSET '26)},
  year={2026},
  url={https://cset26.isi.edu/program.html}
}
```
