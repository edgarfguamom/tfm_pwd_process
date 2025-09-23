import pandas as pd


def safe_quantile(series: pd.Series, q: float):
    series = series.dropna()
    if series.empty:
        return None
    try:
        return float(series.quantile(q))
    except Exception:
        return None


def ensure_length(df: pd.DataFrame) -> pd.Series:
    if "length" in df.columns:
        return df["length"].astype(float)
    if "password_leet" in df.columns:
        return df["password_leet"].astype(str).str.len().astype(float)
    raise ValueError(
        "No se encontró 'length' ni 'password_leet' para derivar longitud."
    )


def to_bool_series(s: pd.Series) -> pd.Series:
    if s is None:
        return pd.Series([], dtype=bool)

    def _tb(x):
        if pd.isna(x):
            return False
        if isinstance(x, (bool, int)):
            return bool(x)
        x = str(x).strip().lower()
        return x in {"1", "true", "t", "yes", "y", "si", "sí"}

    return s.map(_tb)


def top_templates(series: pd.Series, k: int = 5):
    if series is None or series.isna().all():
        return []
    vc = series.dropna().astype(str).value_counts()
    tot = int(vc.sum())
    out = []
    for tpl, cnt in vc.head(k).items():
        out.append(
            {"template": tpl, "count": int(cnt), "pct": (cnt / tot if tot else 0.0)}
        )
    return out
