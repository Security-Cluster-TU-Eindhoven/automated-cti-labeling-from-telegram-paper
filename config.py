import os
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

@dataclass
class PipelineConfig:
    # ---------------------------------------------------------
    # 1. Environment & Paths
    # ---------------------------------------------------------
    project_root: str = field(default_factory=lambda: os.path.dirname(os.path.abspath(__file__)))
    data_dir: str = field(default_factory=lambda: os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    prompts_dir: str = field(default_factory=lambda: os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts"))
    output_dir: str = field(default_factory=lambda: os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))
    
    # Data paths
    messages_file: str = "messages_sample.json"
    exemplar_pool_file: str = "exemplar_pool_sample.json"
    ground_truth_file: str = "ground_truth_sample.json"

    # ---------------------------------------------------------
    # 2. Embedding Model (Section 3.3 / Appendix B)
    # ---------------------------------------------------------
    # Jina-embeddings-v3 used for neighbor retrieval
    embedding_model_id: str = "jinaai/jina-embeddings-v3"
    embedding_device: str = os.getenv("EMBEDDING_DEVICE", "cuda")  # or 'cpu'
    embedding_trust_remote_code: bool = True
    embedding_precision: str = "float32"

    # ---------------------------------------------------------
    # 3. LLM Backend (Table 9)
    # ---------------------------------------------------------
    # Default model: gemma-3-12b-it (Q4_K_M.gguf) run via LM Studio local server
    # Configurable via environment variables (see .env.example)
    llm_backend: str = "lm_studio"
    llm_base_url: str = os.getenv("LM_STUDIO_URL", "http://localhost:1234/v1")
    llm_api_key: str = os.getenv("LM_STUDIO_API_KEY", "lm-studio")
    llm_model: str = os.getenv("LM_STUDIO_MODEL", "gemma-3-12b-it")
    llm_temperature: float = float(os.getenv("LM_STUDIO_TEMP", "0.16"))
    llm_max_context_tokens: int = int(os.getenv("LM_STUDIO_CONTEXT", "10000"))
    llm_seed: int = int(os.getenv("LM_STUDIO_SEED", "843"))

    # ---------------------------------------------------------
    # 4. RAG / Retrieval Parameters (Section 3.3, 3.4, 3.5)
    # ---------------------------------------------------------
    default_num_neighbors: int = 3
    similarity_threshold: float = 0.0  # Tau threshold (0.0, 0.60, 0.70, 0.80)
    threshold_scope: str = "primary"  # "primary", "primary_secondary", "all"
    ordering_strategy: str = "descending"  # "descending", "reorder_213", "reorder_231", "mmr"
    mmr_lambda: float = 0.60
    category_diversity_constraint: bool = True

    # ---------------------------------------------------------
    # 5. Core 8 Taxonomy Attributes (Table 7)
    # ---------------------------------------------------------
    target_attributes: List[str] = field(default_factory=lambda: [
        "CATEGORY",
        "SUPPLY_MODE",
        "TOOL_TYPE",
        "DIGITAL_INFRASTRUCTURE",
        "DATA",
        "ACCOUNT_TYPE",
        "MAIN_CAPABILITY",
        "OTHER_CAPABILITY"
    ])

    def get_messages_path(self) -> str:
        return os.path.join(self.data_dir, self.messages_file)

    def get_exemplar_pool_path(self) -> str:
        return os.path.join(self.data_dir, self.exemplar_pool_file)

    def get_ground_truth_path(self) -> str:
        return os.path.join(self.data_dir, self.ground_truth_file)

    def ensure_directories(self):
        os.makedirs(self.output_dir, exist_ok=True)
