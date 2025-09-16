from __future__ import annotations
from typing import Any, Dict
import numpy as np
import pandas as pd


from policy.config import ScreeningConfig
from policy.utils import sha1_hex, contains_year, digit_suffix_len, now_iso


def add_privacy_and_flags(
    df: pd.DataFrame, screen_cfg: ScreeningConfig
) -> pd.DataFrame:
    df = df.copy()
    df["sha1"] = df["password_leet"].astype(str).map(sha1_hex)
    df["sha1_prefix"] = df["sha1"].str[: screen_cfg.hash_prefix_len]
    df["sha1_suffix"] = df["sha1"].str[screen_cfg.hash_prefix_len :]

    df["has_year"] = df["password_leet"].astype(str).map(contains_year)
    df["suffix_digits_len"] = df["password_leet"].astype(str).map(digit_suffix_len)
    return df


def compute_screening_flags(
    df: pd.DataFrame, cfg: ScreeningConfig
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    df = df.copy()

    grp = df.groupby("password_leet", dropna=False)
    freq = grp.size().rename("global_count")
    ds_count = grp["dataset_id"].nunique().rename("datasets_count")
    base = pd.concat([freq, ds_count], axis=1).reset_index()

    base["seen_in_breaches"] = (base["global_count"] >= cfg.threshold_count) | (
        base["datasets_count"] >= cfg.threshold_datasets
    )

    df = df.merge(
        base[["password_leet", "global_count", "datasets_count", "seen_in_breaches"]],
        on="password_leet",
        how="left",
    )

    q = base["global_count"].quantile([0.5, 0.9, 0.99]).to_dict()
    screening_stats: Dict[str, Any] = {
        "computed_at": now_iso(),
        "total_records": int(len(df)),
        "unique_passwords": int(base.shape[0]),
        "prevalence_quantiles": {k: int(v) for k, v in q.items()},
        "max_prevalence": int(base["global_count"].max()),
        "mean_prevalence": float(base["global_count"].mean()),
        "unique_prefixes": int(
            df["sha1_prefix"].nunique() if "sha1_prefix" in df.columns else np.nan
        ),
        "thresholds": {
            "threshold_count": cfg.threshold_count,
            "threshold_datasets": cfg.threshold_datasets,
            "hash_prefix_len": cfg.hash_prefix_len,
        },
        "seen_in_breaches_rate": float(base["seen_in_breaches"].mean()),
    }

    return df, screening_stats
