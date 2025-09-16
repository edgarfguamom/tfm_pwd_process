from __future__ import annotations
from typing import Tuple
import pandas as pd


def _normalize(col: pd.Series) -> pd.Series:
    """
    Normalización mix-max a una columna de pandas
        Params:
            - col (Series): Columna de pandas a analizar
        Return:
            - (Series): Si la columna no presenta cambios en su normalización
              manda 0.5 caso cantrario se calcula el % de cambio
    """
    col = col.astype(float)
    if col.max() == col.min():
        return pd.Series(0.5, index=col.index)
    return (col - col.min()) / (col.max() - col.min())


def compute_risk_bands(
    df: pd.DataFrame,
    perplexity_col: str = "perplexity",
    weight_perplex: float = 0.5,
    weight_prevalence: float = 0.3,
    weight_screening: float = 0.2,
    q_edges: Tuple[float, float] = (0.33, 0.66),
) -> pd.DataFrame:
    """
    Crea un score de riesgo de 0 a 1 que evalua:
    - Markov: nivel de perplexity (Más riesgo mientras menor sea)
    - Screening:
    - Markov: menor perplexity → mayor riesgo (se invierte y normaliza)
    - Prevalencia: global_count normalizada
    Asigna bandas Low/Med/High por cuantiles del score (por defecto terciles).
    """
    df = df.copy()

    if perplexity_col in df.columns:
        px = df[perplexity_col].astype(float)
        # menor perplex → mayor riesgo
        inv_perplex = -px
        comp_px = _normalize(inv_perplex)
    else:
        comp_px = pd.Series(0.5, index=df.index)

    if "global_count" in df.columns:
        comp_prev = _normalize(df["global_count"].fillna(0))
    else:
        comp_prev = pd.Series(0.5, index=df.index)

    if "seen_in_breaches" in df.columns:
        comp_scr = df["seen_in_breaches"].astype(float).fillna(0.0)
    else:
        comp_scr = pd.Series(0.0, index=df.index)

    score = (
        weight_perplex * comp_px
        + weight_prevalence * comp_prev
        + weight_screening * comp_scr
    )
    df["risk_score"] = score.clip(0, 1)

    q1, q2 = score.quantile([q_edges[0], q_edges[1]])

    def band(s: float) -> str:
        if s <= q1:
            return "low"
        elif s <= q2:
            return "medium"
        return "high"

    df["risk_band"] = df["risk_score"].map(band)
    return df
