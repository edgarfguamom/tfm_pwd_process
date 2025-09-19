from __future__ import annotations
from typing import Any, Dict, Tuple
import re
import pandas as pd
import dataclasses


from policy.config import PolicyConfig
from policy.utils import now_iso


def _ensure_template(df: pd.DataFrame, template_col: str) -> pd.Series:
    if template_col in df.columns:
        return df[template_col].astype(str)

    def simple_tpl(s: str) -> str:
        out = []
        for ch in str(s):
            if "A" <= ch <= "Z":
                out.append("L")
            elif "a" <= ch <= "z":
                out.append("l")
            elif ch.isdigit():
                out.append("D")
            else:
                out.append("S")
        # opcional: comprimir runs: L+ → L{n}, etc. (omito por brevedad)
        return "".join(out)

    return df["password_leet"].astype(str).map(simple_tpl)


def add_template_hot_flag(
    df: pd.DataFrame, pol: PolicyConfig
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Marca df['template_hot'] en base a top-K y/o share mínimo de plantillas.
    Si pol.weight_col está presente, usa suma de pesos; si no, conteo simple.
    """
    df = df.copy()
    tpl = _ensure_template(df, pol.template_col)

    counts = None
    if pol.weight_col and pol.weight_col in df.columns:
        counts = df.groupby(tpl, dropna=False)[pol.weight_col].sum().rename("cnt")
    else:
        counts = tpl.value_counts(dropna=False).rename("cnt")
    total = float(counts.sum())
    stats = counts.to_frame()
    stats["share"] = stats["cnt"] / total
    hot_idx = set(
        stats.sort_values("cnt", ascending=False).head(pol.template_topk).index
    )
    hot_idx |= set(stats[stats["share"] >= pol.template_minshare].index)
    df["template_hot"] = tpl.isin(hot_idx)
    info = {
        "templates_total": int(stats.shape[0]),
        "topk": pol.template_topk,
        "minshare": pol.template_minshare,
        "hot_templates": int(len(hot_idx)),
        "hot_share_sum": float(
            stats.loc[list(hot_idx), "share"].sum() if hot_idx else 0.0
        ),
    }
    return df, info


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

    if pol.use_template_hot:
        df, tpl_info = add_template_hot_flag(df, pol)
        viol_tpl = df["template_hot"]
    else:
        tpl_info = None
        viol_tpl = pd.Series(False, index=df.index)

    policies = {
        "minlen": viol_minlen,
        "year": viol_year,
        "suffix_geX": viol_suffix,
        "screening": viol_screen,
        "template_hot": viol_tpl,
    }
    per_policy = {name: float(mask.mean()) for name, mask in policies.items()}
    combined_any = pd.Series(False, index=df.index)
    for m in policies.values():
        combined_any |= m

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

    out = {
        "computed_at": now_iso(),
        "total": total,
        "policies": dataclasses.asdict(pol),
        "%_affected_per_policy": per_policy,
        "%_affected_any_policy": float(combined_any.mean()),
        "after_allow_count": after_allow,
        "before_count": total,
        "by_dataset": by_dataset,
        "by_domain": by_domain,
    }
    if tpl_info:
        out["template_stats"] = tpl_info

    return out
