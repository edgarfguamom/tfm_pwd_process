import pandas as pd
from collections import Counter


def to_bool(s):
    if pd.isna(s):
        return False
    if isinstance(s, (bool, int)):
        return bool(s)
    s = str(s).strip().lower()
    return s in {"1", "true", "t", "yes", "y", "si", "sí"}


def safe_quantile(series: pd.Series, q: float):
    if series.empty:
        return None
    try:
        return float(series.quantile(q))
    except Exception:
        return None


def top_k_templates(series: pd.Series, k: int = 5):
    if series is None or series.empty:
        return []
    cnt = Counter(series.dropna().astype(str))
    total = sum(cnt.values())
    top = cnt.most_common(k)
    return [
        {"template": t, "count": c, "pct": (c / total if total else 0.0)}
        for t, c in top
    ]


def compute_coverage_at_n(df_dom: pd.DataFrame, n_list, score_col: str):
    """
    Proxy de cobertura@N local por dominio:
    - Ordena por 'score_col' (mejor -> peor) dentro del dominio.
    - Cobertura@N = min(N, |dom|) / |dom| (si interpretas score como ranking del mismo set).
      Para un proxy más informativo, usa 'template' y cobertura de contraseñas cubiertas por top-N plantillas.
    """
    results = {}
    if df_dom.empty:
        return {int(n): 0.0 for n in n_list}
    m = len(df_dom)
    if "template" in df_dom.columns and df_dom["template"].notna().any():
        counts = df_dom["template"].value_counts(dropna=True)
        cum = counts.cumsum()
        for n in n_list:
            n = int(n)
            covered = int(cum.iloc[: min(n, len(cum))].sum()) if not cum.empty else 0
            results[n] = covered / m if m else 0.0
        return results

    asc = True
    if df_dom[score_col].notna().any():
        s_min, s_max = df_dom[score_col].min(), df_dom[score_col].max()
        if s_max is not None and s_min is not None and s_max > 0 and s_max > abs(s_min):
            asc = False

    df_sorted = df_dom.sort_values(score_col, ascending=asc)
    for n in n_list:
        n = int(n)
        covered = min(n, m)
        results[n] = covered / m if m else 0.0
    return results
