"""
================================================================================
 SUPPLEMENTARY ANALYSIS: MINHASH NEAR-DUPLICATE CLUSTERING
================================================================================
 Paper Context (Appendix A.4):
 "An additional preprocessing step can be applied through localized
 near-duplicate clustering. The method uses three-word shingles and MinHash
 signatures, with similarity assessed using a predefined Jaccard or
 embedding-based threshold. This step identifies slightly modified duplicates,
 such as broadcast variants with altered usernames or repeated announcements
 across communities. However, due to its high computational cost, this step
 was ultimately excluded from the pipeline."

 This supplementary script implements the exact 3-word shingle MinHash LSH
 deduplication routine evaluated during research, demonstrating why and how it
 operates, and measuring its filtering effect.
================================================================================
"""

import re
import time
import pandas as pd
from typing import Set, Tuple, List
from datasketch import MinHash, MinHashLSH

def generate_shingles(text: str, k_words: int = 3) -> List[str]:
    """Generates contiguous k-word shingles from cleaned text."""
    words = text.strip().split()
    if len(words) < k_words:
        return [text] if text else []
    return [" ".join(words[i:i + k_words]) for i in range(len(words) - k_words + 1)]

def run_minhash_deduplication(
    df: pd.DataFrame,
    text_column: str = "text",
    threshold: float = 0.85,
    num_perm: int = 128,
    shingle_words: int = 3
) -> Tuple[pd.DataFrame, dict]:
    """
    Applies MinHash Locality-Sensitive Hashing (LSH) over word shingles.
    Returns:
      - deduplicated_df: dataframe with near-duplicates removed
      - audit_stats: dictionary of execution time, duplicate clusters found, etc.
    """
    start_time = time.time()
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    to_remove_indices: Set[int] = set()
    minhashes = {}

    df_clean = df.reset_index(drop=True)

    print(f"[*] Building MinHash signatures (num_perm={num_perm}, shingle_words={shingle_words})...")
    for idx, text in enumerate(df_clean[text_column]):
        if not isinstance(text, str) or not text.strip():
            continue

        shingles = generate_shingles(text, k_words=shingle_words)
        if not shingles:
            continue

        m = MinHash(num_perm=num_perm)
        for s in shingles:
            m.update(s.encode("utf-8"))

        minhashes[idx] = m

        # Query existing clusters in LSH index
        similar_items = lsh.query(m)
        is_duplicate = False
        for sim_idx in similar_items:
            if sim_idx != idx:
                # Pairwise Jaccard confirmation
                jaccard_sim = m.jaccard(minhashes[sim_idx])
                if jaccard_sim >= threshold:
                    to_remove_indices.add(idx)
                    is_duplicate = True
                    break

        if not is_duplicate:
            lsh.insert(idx, m)

    deduplicated_df = df_clean.drop(index=list(to_remove_indices)).copy()
    elapsed = time.time() - start_time

    audit_stats = {
        "input_count": len(df_clean),
        "retained_count": len(deduplicated_df),
        "near_duplicates_removed": len(to_remove_indices),
        "reduction_percentage": (len(to_remove_indices) / len(df_clean) * 100) if len(df_clean) > 0 else 0.0,
        "runtime_seconds": elapsed,
        "jaccard_threshold": threshold,
        "num_perm": num_perm,
        "shingle_words": shingle_words
    }

    return deduplicated_df, audit_stats

if __name__ == "__main__":
    sample_data = [
        {"id": 1, "text": "selling fullz cc dump track 1 2 with pin balance 5k dm me on telegram @user1"},
        {"id": 2, "text": "selling fullz cc dump track 1 2 with pin balance 5k dm me on telegram @user2"}, # broadcast variant
        {"id": 3, "text": "buy offshore bulletproof server dmca ignored fast rdp setup 100gbps"},
        {"id": 4, "text": "selling fullz cc dump track 1 2 with pin balance 5k dm me on telegram @user3"}, # broadcast variant
    ]
    df = pd.DataFrame(sample_data)
    print("Initial sample dataset:\n", df[["id", "text"]])
    dedup_df, stats = run_minhash_deduplication(df, threshold=0.70)
    print("\nMinHash Deduplication Summary:\n", stats)
    print("\nRetained messages:\n", dedup_df[["id", "text"]])
