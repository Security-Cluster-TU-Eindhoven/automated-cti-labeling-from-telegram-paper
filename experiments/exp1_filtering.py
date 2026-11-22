"""
================================================================================
 EXPERIMENT 1: HEURISTIC PRE-FILTERING (L1)
================================================================================
 Reproduces the 6-step filtering pipeline described in Section 3.1 & Appendix A.4:
 Stage 1: Exact duplicate deduplication (keeps earliest chronological occurrence)
 Stage 2: System warning templates removal (14 Telegram service templates)
 Stage 3: Message normalization & empty message stripping
 Stage 4: Normalized duplicates removal
 Stage 5: Language identification (English confidence >= 0.60 via GlotLID/FastText)
 Stage 6: Market segment filtering (Cyberattacks, Digital Infrastructure, Tutorials)
================================================================================
"""

import re
import emoji
import pandas as pd
from typing import List, Dict, Any, Set

WARNING_TEMPLATES = [
    "this channel can't be displayed because it violated telegram's terms of service.",
    "this channel cannot be displayed because it violated telegram's terms of service.",
    "this channel can't be displayed because it violated local laws.",
    "this channel cannot be displayed because it violated local laws.",
    "this channel can't be displayed because it was used to spread pornographic content.",
    "this channel cannot be displayed because it was used to spread pornographic content.",
    "this channel cannot be displayed because it contains sensitive content.",
    "this channel can't be displayed because it contains sensitive content.",
    "this channel can't be displayed because it was used to spread calls to violence.",
    "this channel cannot be displayed because it was used to spread calls to violence.",
    "this channel is unavailable due to copyright infringement.",
    "this channel is not available due to copyright infringement.",
    "this message couldn't be displayed on your device due to copyright infringement.",
    "this message could not be displayed on your device due to copyright infringement.",
]

def normalize_text(text: str) -> str:
    """Strips linebreaks, emojis, URLs, digits, punctuation, and extra whitespace."""
    if not isinstance(text, str):
        return ""
    # Strip emojis
    text = emoji.replace_emoji(text, replace="")
    # Strip URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    # Strip digits and punctuation, keep alphanumeric & spaces
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    # Lowercase and whitespace normalization
    text = " ".join(text.lower().split())
    return text

def is_warning_message(text: str) -> bool:
    clean = text.lower().strip()
    return any(template in clean for template in WARNING_TEMPLATES)

def run_filtering_pipeline(
    df: pd.DataFrame,
    allowed_market_segments: Set[str] = {"Cyberattacks", "Digital Infrastructure", "Tutorials"},
    fasttext_model=None
) -> Dict[str, Any]:
    """
    Executes the 6-stage filtering waterfall and returns filtered DataFrame
    along with reduction statistics matching Figure 2.
    """
    stats = {}
    stats["0_initial_count"] = len(df)

    # Stage 1: Exact Textual Duplicates
    if "created_at" in df.columns:
        df = df.sort_values("created_at")
    df_stage1 = df.drop_duplicates(subset=["text"], keep="first").copy()
    stats["1_exact_dedup_count"] = len(df_stage1)

    # Stage 2: Warning Templates Removal
    df_stage2 = df_stage1[~df_stage1["text"].apply(is_warning_message)].copy()
    stats["2_warning_filtered_count"] = len(df_stage2)

    # Normalization before Stage 3 & 4
    df_stage2["normalized_text"] = df_stage2["text"].apply(normalize_text)

    # Stage 3: Empty Messages Removal
    df_stage3 = df_stage2[df_stage2["normalized_text"].str.strip() != ""].copy()
    stats["3_non_empty_count"] = len(df_stage3)

    # Stage 4: Normalized Duplicates Removal
    df_stage4 = df_stage3.drop_duplicates(subset=["normalized_text"], keep="first").copy()
    stats["4_normalized_dedup_count"] = len(df_stage4)

    # Stage 5: Language Identification (FastText GlotLID >= 0.60 English)
    if fasttext_model is not None:
        def check_english(txt):
            try:
                preds = fasttext_model.predict(txt.replace("\n", " "), k=1)
                lang = preds[0][0].replace("__label__", "")
                conf = preds[1][0]
                return (lang == "eng_Latn" or lang == "en") and conf >= 0.60
            except Exception:
                return True
        df_stage5 = df_stage4[df_stage4["normalized_text"].apply(check_english)].copy()
    else:
        # Dummy pass-through if model weights not locally downloaded
        df_stage5 = df_stage4.copy()
    stats["5_language_filtered_count"] = len(df_stage5)

    # Stage 6: Market Segment Filtering
    if "market_segment" in df_stage5.columns:
        df_stage6 = df_stage5[df_stage5["market_segment"].isin(allowed_market_segments)].copy()
    else:
        df_stage6 = df_stage5.copy()
    stats["6_market_segment_count"] = len(df_stage6)

    return {
        "filtered_df": df_stage6,
        "waterfall_stats": stats
    }
