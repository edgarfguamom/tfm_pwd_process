from __future__ import annotations
from typing import Dict, Any
import pandas as pd
import numpy as np


def recommend_policy(
    sweep_df: pd.DataFrame,
    max_affected: float = 0.35,
    minlen_floor: int = 10,
    suffix_floor: int = 4,
    prefer_screening: bool = True,
    prefer_year: bool = True,
) -> Dict[str, Any]:
    df = sweep_df.copy()
    if "benefit_high" not in df.columns:
        df["benefit_high"] = 0.0

    df = df[(df["minlen"] >= minlen_floor) & (df["suffix_ge"] >= suffix_floor)].copy()
    if df.empty:
        df = sweep_df.copy()

    feas = df[df["affected_any"] <= max_affected]
    if not feas.empty and feas["benefit_high"].max() > 0:
        row = feas.sort_values(
            [
                "benefit_high",
                "minlen",
                "use_screening",
                "block_year",
                "suffix_ge",
                "affected_any",
            ],
            ascending=[
                False,
                False,
                not prefer_screening,
                not prefer_year,
                False,
                True,
            ],
        ).iloc[0]
    elif not feas.empty:
        row = feas.sort_values(
            ["affected_any", "use_screening", "block_year", "minlen", "suffix_ge"],
            ascending=[True, False, False, False, False],
        ).iloc[0]
    else:
        a = df["affected_any"].astype(float)
        b = df["benefit_high"].astype(float)

        lam = 0.7
        an = (a - a.min()) / (a.max() - a.min() + 1e-9)
        bn = (b - b.min()) / (b.max() - b.min() + 1e-9)
        dist = np.sqrt((lam * an) ** 2 + ((1 - lam) * (1 - bn)) ** 2)

        df = df.assign(knee_score=-dist)

        row = df.sort_values(
            [
                "knee_score",
                "benefit_high",
                "affected_any",
                "use_screening",
                "block_year",
                "minlen",
                "suffix_ge",
            ],
            ascending=[False, False, True, False, False, False, False],
        ).iloc[0]

    rec = row.to_dict()
    rec["policy"] = {
        "min_length": int(row["minlen"]),
        "block_year": bool(row["block_year"]),
        "block_numeric_suffix_len": int(row["suffix_ge"]),
        "use_screening_flag": bool(row["use_screening"]),
    }
    if rec["affected_any"] > max_affected:
        rec["note"] = (
            "No hubo combinación ≤ max_affected; se seleccionó la rodilla del frente de Pareto."
        )
        rec["suggested_max_affected"] = float(rec["affected_any"])
    return rec
