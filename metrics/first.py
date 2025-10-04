import pandas as pd

base = pd.read_parquet("evidences/1_5_train_test_data/preprocessed_with_split.parquet")
rb = pd.read_parquet("evidences/4_1_policy/reports/risk_bands.parquet")

enriched = base.merge(rb, on="password_id", how="left")


# Agregados por dominio
def _one_hot_band(s):
    s = s.fillna("unknown").str.lower()
    return (
        (s == "high").astype(int),
        (s == "medium").astype(int),
        (s == "low").astype(int),
    )


rows = []
for dom, g in enriched.groupby("domain", dropna=False):
    n = len(g)
    high, med, low = _one_hot_band(g["risk_band"])
    rows.append(
        {
            "domain": "" if pd.isna(dom) else dom,
            "risk_score_mean_all": float(g["risk_score"].dropna().mean())
            if g["risk_score"].notna().any()
            else None,
            "risk_share_high_all": float(high.mean()) if n else 0.0,
            "risk_share_medium_all": float(med.mean()) if n else 0.0,
            "risk_share_low_all": float(low.mean()) if n else 0.0,
        }
    )
risk_by_domain = pd.DataFrame(rows)
risk_by_domain.to_parquet("evidences/5_metrics/by_domain_risk.parquet", index=False)


base = pd.read_parquet("evidences/1_5_train_test_data/preprocessed_with_split.parquet")
rec = pd.read_parquet("evidences/day4/sensitive_recommend.parquet").iloc[0]

minlen = int(rec["minlen"])
suffix_ge = int(rec["suffix_ge"])
block_year = bool(rec["block_year"])
use_template = bool(rec.get("use_template", False))

if "length" not in base.columns and "password_leet" in base.columns:
    base["length"] = base["password_leet"].astype(str).str.len()

# Reglas booleanas por fila
base["_viol_minlen"] = base["length"] < minlen
base["_viol_suffix"] = (
    base.get("digit_suffix_len", 0).fillna(0).astype(int) >= suffix_ge
)
base["_viol_year"] = base.get("has_year", False).fillna(False).astype(bool)
if use_template and "template" in base.columns:
    # ejemplo: bloquear top-10 plantillas globales (ajusta si prefieres por dominio)
    top_tpl = base["template"].dropna().astype(str).value_counts().head(10).index
    base["_viol_template"] = base["template"].isin(top_tpl)
else:
    base["_viol_template"] = False

base["_viol_any"] = base[
    ["_viol_minlen", "_viol_suffix", "_viol_year", "_viol_template"]
].any(axis=1)

# Agregado por dominio
pol_rows = []
for dom, g in base.groupby("domain", dropna=False):
    n = len(g)
    pol_rows.append(
        {
            "domain": "" if pd.isna(dom) else dom,
            "policy_affected_any": float(g["_viol_any"].mean()) if n else 0.0,
            "policy_affected_minlen": float(g["_viol_minlen"].mean()) if n else 0.0,
            "policy_affected_suffix": float(g["_viol_suffix"].mean()) if n else 0.0,
            "policy_affected_year": float(g["_viol_year"].mean()) if n else 0.0,
            "policy_affected_template": float(g["_viol_template"].mean()) if n else 0.0,
        }
    )
pol_by_domain = pd.DataFrame(pol_rows)
pol_by_domain.to_parquet("reports/by_domain_policy_effects.parquet", index=False)
