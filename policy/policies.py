from __future__ import annotations
from typing import Any, Dict
import pandas as pd


from policy.config import PolicyConfig
from policy.utils import now_iso


def simulate_policies(df: pd.DataFrame, pol: PolicyConfig) -> Dict[str, Any]:
    total = int(len(df))

    viol_minlen = df["length"] < pol.min_length
    viol_year = df["has_year"] if pol.block_year else pd.Series(False, index=df.index)
    viol_suffix = df["suffix_digits_len"] >= pol.block_numeric_suffix_len
    viol_screen = (
        df["seen_in_breaches"]
        if pol.use_screening_flag and "seen_in_breaches" in df.columns
        else pd.Series(False, index=df.index)
    )

    policies = {
        "minlen": viol_minlen,
        "year": viol_year,
        "suffix_ge4": viol_suffix,
        "screening": viol_screen,
    }

    per_policy = {name: float(mask.mean()) for name, mask in policies.items()}

    combined_any = pd.Series(False, index=df.index)
    for m in policies.values():
        combined_any = combined_any | m

    after_allow = int((~combined_any).sum())

    by_dataset = None
    if "dataset_id" in df.columns:
        by_dataset = (
            df.assign(viol_any=combined_any)
            .groupby("dataset_id")
            .agg(total=("password_id", "count"), affected=("viol_any", "mean"))
            .reset_index()
        )
        by_dataset["affected"] = by_dataset["affected"].astype(float)
        by_dataset = by_dataset.to_dict(orient="records")

    by_domain = None
    if "domain" in df.columns:
        by_domain = (
            df.assign(viol_any=combined_any)
            .groupby("domain")
            .agg(total=("password_id", "count"), affected=("viol_any", "mean"))
            .reset_index()
        )
        by_domain["affected"] = by_domain["affected"].astype(float)
        by_domain = by_domain.to_dict(orient="records")

    return {
        "computed_at": now_iso(),
        "total": total,
        "policies": {
            "min_length": pol.min_length,
            "block_year": pol.block_year,
            "block_numeric_suffix_len": pol.block_numeric_suffix_len,
            "use_screening_flag": pol.use_screening_flag,
        },
        "%_affected_per_policy": per_policy,
        "%_affected_any_policy": float(combined_any.mean()),
        "after_allow_count": after_allow,
        "before_count": total,
        "by_dataset": by_dataset,
        "by_domain": by_domain,
    }
