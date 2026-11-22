"""Core metric functions: pooled kappa, macro-f1, krippendorff wrapper."""
from typing import Tuple, Dict
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import cohen_kappa_score, f1_score


def calculate_pooled_kappa(y_u_bin: np.ndarray, y_v_bin: np.ndarray) -> float:
    y_u_flat = y_u_bin.flatten()
    y_v_flat = y_v_bin.flatten()
    if len(np.unique(y_u_flat)) < 2 and len(np.unique(y_v_flat)) < 2:
        return 1.0 if np.array_equal(y_u_flat, y_v_flat) else 0.0
    try:
        return float(cohen_kappa_score(y_u_flat, y_v_flat))
    except Exception:
        return float('nan')


def macro_f1_from_lists(y_u_list, y_v_list):
    mlb = MultiLabelBinarizer()
    mlb.fit(y_u_list + y_v_list)
    u = mlb.transform(y_u_list)
    v = mlb.transform(y_v_list)
    return float(f1_score(v, u, average='macro', zero_division=0))


def compute_macrof1_and_pooled_kappa_for_agents(agents: Dict[str, any], val_df, attr: str = 'category'):
    rows = []
    v_index = val_df.set_index('message_id')
    for name, df in agents.items():
        df_local = df.dropna(subset=['message_id']).copy()
        shared = df_local[df_local['message_id'].isin(v_index.index)]
        if shared.empty:
            rows.append({'Agent': name, 'MacroF1': np.nan, 'PooledKappa': np.nan, 'SharedCount': 0})
            continue
        y_u = [tuple(x) for x in shared[attr]]
        y_v = [tuple(v_index.loc[mid, attr]) for mid in shared['message_id']]
        mlb = MultiLabelBinarizer()
        mlb.fit(y_u + y_v)
        u_bin = mlb.transform(y_u)
        v_bin = mlb.transform(y_v)
        f1 = f1_score(v_bin, u_bin, average='macro', zero_division=0)
        kappa = calculate_pooled_kappa(u_bin, v_bin)
        rows.append({'Agent': name, 'MacroF1': f1, 'PooledKappa': kappa, 'SharedCount': len(shared)})
    import pandas as pd
    return pd.DataFrame(rows)


def run_krippendorff(df_combined, attribute):
    try:
        import krippendorff
    except Exception:
        return float('nan')
    temp_df = df_combined.drop_duplicates(subset=['message_id', 'user']).copy()
    temp_df['label_str'] = temp_df[attribute].apply(lambda x: "|".join(x) if x else "NONE")
    pivot = temp_df.pivot(index='message_id', columns='user', values='label_str')
    unique_vals = pd.unique(pivot.values.ravel())
    val_to_id = {val: i for i, val in enumerate(unique_vals) if pd.notna(val)}
    reliability_matrix = pivot.map(lambda x: val_to_id.get(x, np.nan)).values.T
    try:
        return krippendorff.alpha(reliability_data=reliability_matrix, level_of_measurement='nominal')
    except Exception:
        return float('nan')
