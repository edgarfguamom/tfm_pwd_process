import json
import pandas as pd


def _bool(x):
    return (
        bool(x)
        if isinstance(x, (bool, int, float))
        else str(x).strip().lower() in {"1", "true", "t", "yes", "y", "si", "sí"}
    )


def compute_policy_effects_by_domain(
    df: pd.DataFrame, policy_path: str, policy_effects_path: str = None
) -> pd.DataFrame:
    if policy_path is None:
        return pd.DataFrame(columns=["domain"])

    with open(policy_path, "r", encoding="utf-8") as f:
        pol = json.load(f)

    minlen = int(pol.get("minlen", pol.get("policy", {}).get("min_length", 0)))
    suffix_ge = int(
        pol.get(
            "suffix_ge",
            pol.get("policy", {}).get("block_numeric_suffix_len", 10**9) or 10**9,
        )
    )
    block_year = _bool(
        pol.get("block_year", pol.get("policy", {}).get("block_year", False))
    )
    use_screen = _bool(
        pol.get("use_screening", pol.get("policy", {}).get("use_screening_flag", False))
    )
    use_t_hot = _bool(pol.get("use_template", False))

    tpl_topk = None
    tpl_minshare = None
    if policy_effects_path:
        try:
            with open(policy_effects_path, "r", encoding="utf-8") as f:
                pe = json.load(f)
            P = pe.get("policies", {})
            tpl_topk = (
                int(P.get("template_topk")) if P.get("use_template_hot") else None
            )
            tpl_minshare = (
                float(P.get("template_minshare")) if P.get("use_template_hot") else None
            )
        except Exception:
            pass

    # Asegura columnas mínimas
    dfe = df.copy()
    if "length" not in dfe.columns and "password_leet" in dfe.columns:
        dfe["length"] = dfe["password_leet"].astype(str).str.len()

    # Flags fila a fila
    dfe["_viol_minlen"] = dfe["length"] < minlen if "length" in dfe.columns else False
    dfe["_viol_suffix"] = (
        (dfe.get("digit_suffix_len", 0).fillna(0).astype(int) >= suffix_ge)
        if suffix_ge < 10**8
        else False
    )
    dfe["_viol_year"] = (
        dfe.get("has_year", False).fillna(False).astype(bool) if block_year else False
    )

    # Template hot (global por share/topk) si se pide
    if use_t_hot and "template" in dfe.columns:
        tpl_series = dfe["template"].dropna().astype(str)
        if not tpl_series.empty:
            vc = tpl_series.value_counts()
            total = int(vc.sum())
            vc_share = (vc / total).sort_values(ascending=False)
            # Si tienes límites en policy_effects, respétalos; si no, usa por defecto top-15 o share>=2.5%
            topk = tpl_topk if tpl_topk is not None else 15
            thr = tpl_minshare if tpl_minshare is not None else 0.025
            hot = vc_share[vc_share >= thr].head(topk).index
            dfe["_viol_template"] = dfe["template"].isin(hot)
        else:
            dfe["_viol_template"] = False
    else:
        dfe["_viol_template"] = False

    # Screening (si tu pipeline ya marcó una columna de screening)
    # Ajusta el nombre si tu flag se llama distinto.
    dfe["_viol_screening"] = (
        dfe.get("flag_screening", False).fillna(False).astype(bool)
        if use_screen
        else False
    )

    dfe["_viol_any"] = dfe[
        [
            "_viol_minlen",
            "_viol_suffix",
            "_viol_year",
            "_viol_template",
            "_viol_screening",
        ]
    ].any(axis=1)

    # Agrega por dominio
    rows = []
    for dom, g in dfe.groupby("domain", dropna=False):
        n = len(g)

        def mean_bool(col):
            return float(g[col].mean()) if n and col in g.columns else 0.0

        rows.append(
            {
                "domain": "" if pd.isna(dom) else dom,
                "policy_affected_any": mean_bool("_viol_any"),
                "policy_affected_minlen": mean_bool("_viol_minlen"),
                "policy_affected_suffix": mean_bool("_viol_suffix"),
                "policy_affected_year": mean_bool("_viol_year"),
                "policy_affected_template": mean_bool("_viol_template"),
                "policy_affected_screening": mean_bool("_viol_screening"),
            }
        )
    return pd.DataFrame(rows)
