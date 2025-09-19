from __future__ import annotations
from typing import Tuple, Optional
import numpy as np
import pandas as pd


def _normalize(col: pd.Series) -> pd.Series:
    col = pd.to_numeric(col, errors="coerce").fillna(0.0).astype(float)
    cmin, cmax = col.min(), col.max()
    if cmax == cmin:
        return pd.Series(0.5, index=col.index)
    return (col - cmin) / (cmax - cmin)


def compute_risk_bands(
    df: pd.DataFrame,
    perplexity_col: str = "perplexity",
    weight_perplex: float = 0.5,
    weight_prevalence: float = 0.2,
    weight_screening: float = 0.1,
    use_template_prevalence: bool = True,
    template_col: str = "template",
    weight_template: float = 0.2,
    use_length_fallback: bool = True,
    weight_length: float = 0.1,
    prevalence_log1p: bool = True,
    q_edges: Tuple[float, float] = (0.33, 0.66),
) -> pd.DataFrame:
    """
    Calcula risk_score ∈[0,1] combinando:
      - (inv) perplejidad de Markov   → weight_perplex
      - prevalencia global (global_count, con log1p opcional) → weight_prevalence
      - flag de screening (0/1)       → weight_screening
      - (nuevo) share de plantilla (PCFG) → weight_template
      - (opcional) fallback por longitud (más corta → más riesgo) → weight_length

    Asigna risk_band = low/medium/high por cuantiles (terciles por defecto).
    """
    df = df.copy()

    # --- Perplexity (menor perplex → mayor riesgo) ---
    if perplexity_col in df.columns:
        px = pd.to_numeric(df[perplexity_col], errors="coerce")
        comp_px = _normalize(-px)  # invertir
    else:
        comp_px = pd.Series(0.5, index=df.index)
        if use_length_fallback and "length" in df.columns and weight_length > 0:
            # longitudes menores → mayor riesgo
            comp_len = _normalize(-pd.to_numeric(df["length"], errors="coerce"))
        else:
            comp_len = pd.Series(0.0, index=df.index)
            weight_length = 0.0  # garantiza que no cuenta

    # --- Prevalencia global (empírica) ---
    if "global_count" in df.columns:
        prev = pd.to_numeric(df["global_count"], errors="coerce").fillna(0.0)
        if prevalence_log1p:
            prev = np.log1p(prev)
        comp_prev = _normalize(prev)
    else:
        comp_prev = pd.Series(0.5, index=df.index)

    # --- Screening (flag 0/1) ---
    if "seen_in_breaches" in df.columns:
        comp_scr = (
            pd.to_numeric(df["seen_in_breaches"], errors="coerce")
            .fillna(0.0)
            .astype(float)
        )
    else:
        comp_scr = pd.Series(0.0, index=df.index)

    # --- NUEVO: Prevalencia por plantilla (share) ---
    if use_template_prevalence and template_col in df.columns:
        tpl = df[template_col].astype(str)
        tpl_share = tpl.map(tpl.value_counts(dropna=False) / len(df))
        comp_tpl = _normalize(tpl_share)
    else:
        comp_tpl = pd.Series(0.5, index=df.index)
        weight_template = 0.0  # si no hay plantilla, que no cuente

    # --- Combinar con reescalado de pesos ---
    w = {
        "px": weight_perplex,
        "prev": weight_prevalence,
        "scr": weight_screening,
        "tpl": weight_template,
        "len": weight_length if (perplexity_col not in df.columns) else 0.0,
    }
    wsum = sum(w.values()) or 1.0
    for k in list(w.keys()):
        w[k] = w[k] / wsum  # normaliza a suma 1

    score = (
        w["px"] * comp_px
        + w["prev"] * comp_prev
        + w["scr"] * comp_scr
        + w["tpl"] * comp_tpl
    )
    if "len" in w and w["len"] > 0:
        score = score + w["len"] * (comp_len if "comp_len" in locals() else 0.0)

    df["risk_score"] = score.clip(0, 1)

    # --- Bandas por cuantiles (robusto a ties) ---
    q1, q2 = df["risk_score"].quantile([q_edges[0], q_edges[1]])

    def band(s: float) -> str:
        if s <= q1:
            return "low"
        elif s <= q2:
            return "medium"
        return "high"

    df["risk_band"] = df["risk_score"].map(band)
    return df
