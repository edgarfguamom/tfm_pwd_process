from __future__ import annotations
from typing import Dict, Any
import pandas as pd


def recommend_policy(
    sweep_df: pd.DataFrame, max_affected: float = 0.35, prefer_longer: bool = True
) -> Dict[str, Any]:
    """
    Selecciona la política mínima viable (PMV) bajo una restricción de % máximo afectado.
    Heurística: minimizar affected_any; desempata priorizando mayor minlen si prefer_longer=True.
    Devuelve dict con la combinación y métricas clave.
    """
    cand = sweep_df[sweep_df["affected_any"] <= max_affected]
    if cand.empty:
        # Si no hay combinación bajo el límite, devuelve la mejor (menor afectación absoluta)
        row = sweep_df.sort_values(
            ["affected_any", "minlen" if prefer_longer else "suffix_ge"],
            ascending=[True, False if prefer_longer else True],
        ).iloc[0]
    else:
        row = cand.sort_values(
            ["affected_any", "minlen" if prefer_longer else "suffix_ge"],
            ascending=[True, False if prefer_longer else True],
        ).iloc[0]

    combo = row.to_dict()
    combo["policy"] = {
        "min_length": int(row["minlen"]),
        "block_year": bool(row["block_year"]),
        "block_numeric_suffix_len": int(row["suffix_ge"]),
        "use_screening_flag": bool(row["use_screening"]),
    }
    return combo
