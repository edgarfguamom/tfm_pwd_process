from typing import Iterable
import pandas as pd
import numpy as np


def coverage_by_templates_df(df: pd.DataFrame, K_list=(10, 100, 1000)) -> pd.DataFrame:
    rows = []
    for dom, g in df.groupby("domain", dropna=False):
        r = {"domain": "" if pd.isna(dom) else dom}
        s = g.get("template")
        if s is None or s.isna().all():
            for K in K_list:
                r[f"coverage_tpl_at_{K}"] = 0.0
        else:
            vc = s.dropna().astype(str).value_counts()
            n = len(g)  # ¡denominador correcto: nº de contraseñas del dominio!
            cum = vc.cumsum()
            for K in K_list:
                covered = int(cum.iloc[: min(K, len(cum))].sum()) if n else 0
                val = (covered / n) if n else 0.0
                r[f"coverage_tpl_at_{K}"] = max(
                    0.0, min(1.0, float(val))
                )  # clip a [0,1]
        rows.append(r)
    return pd.DataFrame(rows)


def coverage_mass_by_score_df(
    df: pd.DataFrame,
    score_col: str,
    K_list: Iterable[int],
    split_col: str = "split",
    test_value: str = "test",
    is_logprob: bool = True,
    out_suffix: str = "_test",
) -> pd.DataFrame:
    rows = []
    if score_col not in df.columns:
        return pd.DataFrame(columns=["domain"])
    if split_col in df.columns:
        dft = df[df[split_col].eq(test_value)].copy()
    else:
        dft = df.copy()  # Para que no de error

    dft = dft.dropna(subset=[score_col])
    for dom, g in dft.groupby("domain", dropna=False):
        r = {"domain": "" if pd.isna(dom) else dom, f"n{out_suffix}": len(g)}
        s = g[score_col].astype(float)
        if s.empty:
            for K in K_list:
                r[f"coverage_mass_at_{K}{out_suffix}"] = 0.0
        else:
            # p = exp(logp) o exp(-nll)
            p = np.exp(s) if is_logprob else np.exp(-s)
            tot = p.sum()
            if not np.isfinite(tot) or tot <= 0:
                for K in K_list:
                    r[f"coverage_mass_at_{K}{out_suffix}"] = 0.0
            else:
                p = p / tot
                ps = pd.Series(p).sort_values(ascending=False)
                for K in K_list:
                    r[f"coverage_mass_at_{K}{out_suffix}"] = float(
                        ps.iloc[: min(K, len(ps))].sum()
                    )
        rows.append(r)
    return pd.DataFrame(rows)
