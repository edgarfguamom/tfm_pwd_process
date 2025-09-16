from __future__ import annotations
from typing import Iterable
import itertools
import pandas as pd


def sweep_policies(
    df: pd.DataFrame,
    minlen_range: Iterable[int] = range(8, 17),
    suffix_range: Iterable[int] = range(2, 7),
    block_year_opts: Iterable[bool] = (True, False),
    use_screening_opts: Iterable[bool] = (True, False),
) -> pd.DataFrame:
    """
    Recorre una cuadrícula de políticas y devuelve una tabla de sensibilidad.
    Requiere columnas: length, suffix_digits_len, has_year (y seen_in_breaches si se usa screening).
    """
    total = int(len(df))
    cols = [
        "minlen",
        "suffix_ge",
        "block_year",
        "use_screening",
        "affected_any",
        "affected_minlen",
        "affected_suffix",
        "affected_year",
        "affected_screening",
        "before_count",
        "after_allow",
    ]
    if total == 0:
        return pd.DataFrame(columns=cols)

    length = df["length"]
    suffix_len = df["suffix_digits_len"].fillna(0)  # llenado de columnas vacias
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

    rows = []
    for ml, sg, by, us in itertools.product(
        minlen_range, suffix_range, block_year_opts, use_screening_opts
    ):
        viol_minlen = length < ml
        viol_suffix = suffix_len >= sg
        viol_year = has_year if by else pd.Series(False, dtype=bool, index=df.index)
        viol_screen = seen if us else pd.Series(False, dtype=bool, index=df.index)

        combined = viol_minlen | viol_suffix | viol_year | viol_screen

        row = {
            "minlen": int(ml),
            "suffix_ge": int(sg),
            "block_year": bool(by),
            "use_screening": bool(us),
            "affected_any": float(combined.mean()),
            "affected_minlen": float(viol_minlen.mean()),
            "affected_suffix": float(viol_suffix.mean()),
            "affected_year": float(viol_year.mean()),
            "affected_screening": float(viol_screen.mean()),
            "before_count": total,
            "after_allow": int((~combined).sum()),
        }
        rows.append(row)

    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(
        ["minlen", "suffix_ge", "block_year", "use_screening"]
    ).reset_index(drop=True)
