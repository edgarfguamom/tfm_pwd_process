from __future__ import annotations
from typing import Iterable, Optional
import itertools
import pandas as pd


def sweep_policies(
    df: pd.DataFrame,
    minlen_range: Iterable[int] = range(8, 17),
    suffix_range: Iterable[int] = range(2, 7),
    block_year_opts: Iterable[bool] = (True, False),
    use_screening_opts: Iterable[bool] = (True, False),
    use_template_opts: Iterable[bool] = (True, False),
    high_mask: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    Recorre una cuadrícula de políticas y devuelve una tabla de sensibilidad + beneficio sobre riesgo alto.
    Requiere columnas: length, suffix_digits_len, has_year (y opcionalmente seen_in_breaches, template_hot, risk_band).
    """
    total = int(len(df))
    cols = [
        "minlen",
        "suffix_ge",
        "block_year",
        "use_screening",
        "use_template",
        "affected_any",
        "affected_minlen",
        "affected_suffix",
        "affected_year",
        "affected_screening",
        "affected_template",
        "before_count",
        "after_allow",
        "benefit_high",
    ]
    if total == 0:
        return pd.DataFrame(columns=cols)

    # Comprobaciones mínimas
    missing = [c for c in ["length", "suffix_digits_len"] if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")

    length = df["length"]
    suffix_len = df["suffix_digits_len"].fillna(0)

    has_year = (
        df["has_year"].fillna(False).astype(bool)
        if "has_year" in df.columns
        else pd.Series(False, dtype=bool, index=df.index)
    )
    seen = (
        df["seen_in_breaches"].fillna(False).astype(bool)
        if "seen_in_breaches" in df.columns
        else pd.Series(False, dtype=bool, index=df.index)
    )

    # Riesgo alto (benefit_high)
    if high_mask is None:
        if "risk_band" in df.columns:
            high_mask = df["risk_band"].astype(str).eq("high")
        else:
            high_mask = pd.Series(False, dtype=bool, index=df.index)
    else:
        high_mask = high_mask.fillna(False).astype(bool)

    # Templates
    template_hot = (
        df["template_hot"].fillna(False).astype(bool)
        if "template_hot" in df.columns
        else pd.Series(False, dtype=bool, index=df.index)
    )

    false_series = pd.Series(False, dtype=bool, index=df.index)

    rows = []
    for ml, sg, by, us, ut in itertools.product(
        minlen_range,
        suffix_range,
        block_year_opts,
        use_screening_opts,
        use_template_opts,
    ):
        viol_minlen = length < ml
        viol_suffix = suffix_len >= sg
        viol_year = has_year if by else false_series
        viol_screen = seen if us else false_series
        viol_tpl = template_hot if ut else false_series

        combined = viol_minlen | viol_suffix | viol_year | viol_screen | viol_tpl

        rows.append(
            {
                "minlen": int(ml),
                "suffix_ge": int(sg),
                "block_year": bool(by),
                "use_screening": bool(us),
                "use_template": bool(ut),
                "affected_template": float(viol_tpl.mean()),
                "affected_any": float(combined.mean()),
                "affected_minlen": float(viol_minlen.mean()),
                "affected_suffix": float(viol_suffix.mean()),
                "affected_year": float(viol_year.mean()),
                "affected_screening": float(viol_screen.mean()),
                "before_count": total,
                "after_allow": int((~combined).sum()),
                "benefit_high": float((combined & high_mask).mean()),
            }
        )

    return pd.DataFrame(rows, columns=cols)
