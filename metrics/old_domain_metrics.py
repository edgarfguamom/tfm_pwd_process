import pandas as pd
import numpy as np


def pct(x):
    return float(np.mean(x)) if len(x) else 0.0


def compute_by_domain(df, k_suffix=4):
    if "digit_suffix_len" not in df.columns:
        df["digit_suffix_len"] = (
            df["password_leet"].str.extract(r"(\d+)$").fillna("").str.len()
        )
    if "has_year" not in df.columns:
        df["has_year"] = df["password_leet"].str.contains(r"(?:19|20)\d{2}", regex=True)

    agg = (
        df.groupby("domain")
        .agg(
            n_passwords=("password_id", "nunique"),
            n_users=("email_id", "nunique"),
            length_mean=("length", "mean"),
            length_median=("length", "median"),
            length_p95=("length", lambda s: np.percentile(s, 95)),
            pct_suffix_ge_k=("digit_suffix_len", lambda s: pct(s >= k_suffix)),
            pct_has_year=("has_year", lambda s: pct(s)),
        )
        .reset_index()
    )
    return agg


def coverage_at_N(df_markov, Ns=(10, 100, 1000, 10000), rel_fracs=(0.01, 0.05, 0.10)):
    df_markov = df_markov.sort_values(
        ["domain", "perplexity"], ascending=[True, True]
    ).copy()
    df_markov["rank_local"] = df_markov.groupby("domain").cumcount() + 1
    sizes = df_markov.groupby("domain").size().rename("n").reset_index()

    cov_abs = []
    for N in Ns:
        tmp = (
            df_markov.assign(hit=lambda r: r["rank_local"] <= N)
            .groupby("domain")["hit"]
            .mean()
            .rename(f"cov@{N}")
            .reset_index()
        )
        cov_abs.append(tmp)
    cov_abs = cov_abs[0].merge(cov_abs[1], on="domain", how="outer")
    for tmp in cov_abs[2:]:
        cov_abs = cov_abs.merge(tmp, on="domain", how="outer")

    cov_rel = []
    for f in rel_fracs:
        tmpN = sizes.assign(N=lambda r: np.maximum(1, (r["n"] * f).astype(int)))
        df_rel = df_markov.merge(tmpN[["domain", "N"]], on="domain", how="left")
        tmp = (
            df_rel.assign(hit=lambda r: r["rank_local"] <= r["N"])
            .groupby("domain")["hit"]
            .mean()
            .rename(f"cov@{int(f * 100)}pct")
            .reset_index()
        )
        cov_rel.append(tmp)
    cov_rel = (
        cov_rel[0]
        .merge(cov_rel[1], on="domain", how="outer")
        .merge(cov_rel[2], on="domain", how="outer")
    )

    cov = sizes.merge(cov_abs, on="domain", how="left").merge(
        cov_rel, on="domain", how="left"
    )
    return cov


def top_templates(df_templates, topn=5):
    gr = (
        df_templates.groupby(["domain", "pcfg_template"])
        .size()
        .rename("count")
        .reset_index()
    )
    gr["rank"] = gr.groupby("domain")["count"].rank("dense", ascending=False)
    top = gr[gr["rank"] <= topn].copy()
    totals = gr.groupby("domain")["count"].sum().rename("total")
    top = top.merge(totals, on="domain", how="left")
    top["share"] = top["count"] / top["total"]
    return top.sort_values(["domain", "count"], ascending=[True, False])
