from __future__ import annotations
from typing import Any, Dict, Tuple
import pandas as pd
import dataclasses
import math


from policy.config import PolicyConfig
from policy.utils import now_iso, etld1_series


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


def _wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """IC de Wilson para proporción p = k/n (95% por defecto). Devuelve (lo, hi)."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = p + z**2 / (2 * n)
    adj = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    lo = max(0.0, (centre - adj) / denom)
    hi = min(1.0, (centre + adj) / denom)
    return (lo, hi)


def _domain_summary(
    df: pd.DataFrame,
    combined_mask: pd.Series,
    dom_col: str = "domain",
    min_n: int = 50,
    group_etld1: bool = True,
) -> list[dict]:
    """
    Devuelve una lista de dicts [{domain,total,affected,affected_lo,affected_hi,affected_count}] filtrada por min_n.
    """
    if dom_col not in df.columns:
        return []
    work = df[[dom_col]].copy()
    work["viol_any"] = combined_mask.values
    if group_etld1:
        work["_group"] = etld1_series(work[dom_col])
    else:
        work["_group"] = work[dom_col].astype(str).str.lower()

    g = (
        work.groupby("_group", dropna=False)
        .agg(
            total=("viol_any", "size"),
            affected=("viol_any", "mean"),
            affected_count=("viol_any", "sum"),
        )
        .reset_index()
    )
    # Filtro de estabilidad
    g = g[g["total"] >= int(min_n)].copy()
    # IC de Wilson
    ci = g.apply(
        lambda r: _wilson_interval(int(r["affected_count"]), int(r["total"])),
        axis=1,
        result_type="expand",
    )
    g["affected_lo"] = ci[0].astype(float)
    g["affected_hi"] = ci[1].astype(float)
    # Orden por impacto absoluto (más útil para priorizar)
    g = g.sort_values(["affected_count", "affected"], ascending=[False, False])
    # Renombra
    g = g.rename(columns={"_group": "domain"})
    # A tipos nativos
    g["total"] = g["total"].astype(int)
    g["affected"] = g["affected"].astype(float)
    g["affected_count"] = g["affected_count"].astype(int)
    g["affected_lo"] = g["affected_lo"].astype(float)
    g["affected_hi"] = g["affected_hi"].astype(float)
    return g.to_dict(orient="records")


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
    by_domain_raw = None
    if "domain" in df.columns:
        by_domain_raw_df = (
            df.assign(viol_any=combined_any)
            .groupby("domain")
            .agg(total=("password_id", "count"), affected=("viol_any", "mean"))
            .reset_index()
        )
        by_domain_raw_df["affected"] = by_domain_raw_df["affected"].astype(float)
        by_domain_raw = by_domain_raw_df.to_dict(orient="records")

        # vista estable (filtrada y agregada por eTLD+1)
        by_domain = _domain_summary(
            df.assign(),
            combined_any,
            dom_col="domain",
            min_n=getattr(pol, "min_domain_n", 50),
            group_etld1=getattr(pol, "group_etld1", True),
        )
    else:
        by_domain = None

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
        "by_domain_raw": by_domain_raw,
    }
    if tpl_info:
        out["template_stats"] = tpl_info

    return out
