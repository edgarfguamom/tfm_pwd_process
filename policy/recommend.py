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

    # Valor por coste (vpc) para desempatar/priorizar
    df["vpc"] = df["benefit_high"].fillna(0.0) / (df["affected_any"].fillna(0.0) + 1e-9)

    # Filtros de “calidad mínima”
    df = df[(df["minlen"] >= minlen_floor) & (df["suffix_ge"] >= suffix_floor)].copy()
    if df.empty:
        df = sweep_df.copy()
        df["vpc"] = df["benefit_high"].fillna(0.0) / (
            df["affected_any"].fillna(0.0) + 1e-9
        )

    feas = df[df["affected_any"] <= max_affected]

    if not feas.empty and feas["benefit_high"].max() > 0:
        # Prioriza beneficio y valor por coste; luego coste y preferencias
        row = feas.sort_values(
            [
                "benefit_high",  # mucho beneficio primero
                "vpc",  # mejor ratio beneficio/coste
                "affected_any",  # menor coste
                "use_screening",  # según preferencia
                "block_year",
                "use_template",  # si quieres favorecer plantillas: ponlo antes
                "minlen",
                "suffix_ge",
            ],
            ascending=[
                False,  # benefit_high
                False,  # vpc
                True,  # affected_any
                not prefer_screening,
                not prefer_year,
                False,  # use_template (True antes de False si lo pones aquí)
                False,  # minlen (más largo primero si empata)
                False,  # suffix_ge
            ],
        ).iloc[0]
    elif not feas.empty:
        # Si todo tiene beneficio 0, elige por menor coste + preferencias
        row = feas.sort_values(
            [
                "affected_any",
                "use_template",
                "use_screening",
                "block_year",
                "minlen",
                "suffix_ge",
            ],
            ascending=[True, False, False, False, False, False],
        ).iloc[0]
    else:
        # Rodilla del frente de Pareto (sin factibles bajo el tope)
        a = df["affected_any"].astype(float)
        b = df["benefit_high"].astype(float)
        lam = 0.7
        an = (a - a.min()) / (a.max() - a.min() + 1e-9)
        bn = (b - b.min()) / (b.max() - b.min() + 1e-9)
        dist = np.sqrt((lam * an) ** 2 + ((1 - lam) * (1 - bn)) ** 2)
        df = df.assign(knee_score=-dist)
        # Incluye vpc como desempate aquí también
        row = df.sort_values(
            [
                "knee_score",
                "benefit_high",
                "vpc",
                "affected_any",
                "use_template",
                "minlen",
                "suffix_ge",
            ],
            ascending=[False, False, False, True, False, False, False],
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
