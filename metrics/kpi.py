import json
import pandas as pd
from metrics.utils import ensure_length, to_bool_series, safe_quantile, top_templates


def compute_kpis_all(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dom, g in df.groupby("domain", dropna=False):
        L = ensure_length(g)
        has_year = to_bool_series(g.get("has_year", pd.Series([False] * len(g))))
        digit_suffix = (
            g.get("digit_suffix_len", pd.Series([0] * len(g))).fillna(0).astype(float)
        )

        rows.append(
            {
                "domain": "" if pd.isna(dom) else dom,
                "n_all": int(len(g)),
                "length_mean_all": float(L.mean()) if len(L) else None,
                "length_median_all": float(L.median()) if len(L) else None,
                "length_p95_all": safe_quantile(L, 0.95),
                "with_year_all": float(has_year.mean()) if len(g) else 0.0,
                "with_digit_suffix_all": float((digit_suffix > 0).mean())
                if len(g)
                else 0.0,
                "top_templates_all": json.dumps(
                    top_templates(g.get("template"), k=5), ensure_ascii=False
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("n_all", ascending=False, kind="stable")
