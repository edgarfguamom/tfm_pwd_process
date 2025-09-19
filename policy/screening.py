from __future__ import annotations
from typing import Any, Dict
import numpy as np
import pandas as pd
import dataclasses


from policy.config import ScreeningConfig
from policy.utils import sha1_hex, contains_year, digit_suffix_len, now_iso


def add_privacy_and_flags(
    df: pd.DataFrame, screen_cfg: ScreeningConfig
) -> pd.DataFrame:
    df = df.copy()
    df["sha1"] = df["password_leet"].astype(str).map(sha1_hex)
    df["sha1_prefix"] = df["sha1"].str[: screen_cfg.hash_prefix_len]
    df["sha1_suffix"] = df["sha1"].str[screen_cfg.hash_prefix_len :]

    if "has_year" not in df.columns:
        df["has_year"] = df["password_leet"].astype(str).map(contains_year)

    if "suffix_digits_len" not in df.columns:
        df["suffix_digits_len"] = df["password_leet"].astype(str).map(digit_suffix_len)
    return df


def compute_screening_flags(
    df: pd.DataFrame, cfg: ScreeningConfig, *, weight_col: str | None = None
) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    if weight_col and weight_col in df.columns:
        agg = (
            df.groupby("password_leet", dropna=False)
            .agg(
                global_count=(weight_col, "sum"),
                datasets_count=("dataset_id", "nunique"),
            )
            .reset_index()
        )
    else:
        agg = (
            df.groupby("password_leet", dropna=False)
            .agg(
                global_count=("password_leet", "size"),
                datasets_count=("dataset_id", "nunique"),
            )
            .reset_index()
        )

    agg["seen_in_breaches"] = (agg["global_count"] >= cfg.threshold_count) | (
        agg["datasets_count"] >= cfg.threshold_datasets
    )

    df = df.merge(
        agg[["password_leet", "global_count", "datasets_count", "seen_in_breaches"]],
        on="password_leet",
        how="left",
    )

    q = agg["global_count"].quantile([0.5, 0.9, 0.99]).to_dict()
    screening_stats = {
        "computed_at": now_iso(),
        "total_records": int(len(df)),
        "unique_passwords": int(agg.shape[0]),
        "prevalence_quantiles": {k: int(v) for k, v in q.items()},
        "max_prevalence": int(agg["global_count"].max()),
        "mean_prevalence": float(agg["global_count"].mean()),
        "thresholds": dataclasses.asdict(cfg),
        "seen_in_breaches_rate": float(agg["seen_in_breaches"].mean()),
    }
    return df, screening_stats
