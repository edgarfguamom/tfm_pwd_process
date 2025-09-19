import os
import json
import math
import argparse
from collections import Counter, defaultdict
import pandas as pd
from metrics.utils import to_bool, safe_quantile, top_k_templates, compute_coverage_at_n


def compute_metrics(
    df: pd.DataFrame,
    coverage=False,
    coverage_n=(10, 100, 1000),
    coverage_by="score_pcfg",
):
    # Normaliza columnas mínimas
    if "length" not in df.columns:
        df = df.assign(length=df["password_leet"].astype(str).str.len())

    if "has_year" in df.columns:
        df["has_year"] = df["has_year"].apply(to_bool)
    else:
        df["has_year"] = False

    if "digit_suffix_len" not in df.columns:
        df["digit_suffix_len"] = 0

    # Por si vienen strings "None"
    if "template" in df.columns:
        df.loc[df["template"].isin(["", "None", "nan", "NaN", None]), "template"] = (
            pd.NA
        )

    groups = df.groupby("domain", dropna=False, sort=False)

    rows = []
    coverage_map = {}

    for dom, g in groups:
        g_len = g["length"].dropna()
        n = int(len(g))
        if n == 0:
            continue

        mean_len = float(g_len.mean()) if not g_len.empty else None
        median_len = float(g_len.median()) if not g_len.empty else None
        p95_len = safe_quantile(g_len, 0.95)

        pct_year = float(g["has_year"].mean()) if "has_year" in g.columns and n else 0.0
        pct_suffix = (
            float((g["digit_suffix_len"] > 0).mean())
            if "digit_suffix_len" in g.columns and n
            else 0.0
        )

        top5 = top_k_templates(
            g["template"] if "template" in g.columns else pd.Series([], dtype=object),
            k=5,
        )

        row = {
            "domain": dom if pd.notna(dom) else "",
            "n_passwords": n,
            "length_mean": mean_len,
            "length_median": median_len,
            "length_p95": p95_len,
            "pct_with_year": pct_year,
            "pct_with_digit_suffix": pct_suffix,
            "top_templates": json.dumps(top5, ensure_ascii=False),
        }
        rows.append(row)

        if coverage and (coverage_by in g.columns):
            cov = compute_coverage_at_n(g, coverage_n, coverage_by)
            coverage_map[dom if pd.notna(dom) else ""] = cov

    metrics = pd.DataFrame(rows)

    # Anexa cobertura en columnas si se pidió
    if coverage and coverage_map:
        for n in map(int, coverage_n):
            col = f"coverage_at_{n}"
            metrics[col] = metrics["domain"].map(
                lambda d: coverage_map.get(d, {}).get(n, 0.0)
            )

    # Orden útil para RR. HH.: más volumen primero
    metrics = metrics.sort_values(
        ["n_passwords", "domain"], ascending=[False, True], kind="stable"
    )
    return metrics
