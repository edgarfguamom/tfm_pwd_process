import pandas as pd
import numpy as np

from policy.io import load_inputs, normalize_columns
from policy.policies import add_template_hot_flag, PolicyConfig
from policy.screening import add_privacy_and_flags, compute_screening_flags
from policy.config import ScreeningConfig
from policy.risk import compute_risk_bands


# === 0) Configura rutas/flags IGUALES a los del sweep ===
PATH_MAIN = "evidences/1_5_train_test_data/preprocessed_with_split.parquet"
PATH_SWEEP = "evidences/4_policy/reports/sensitivity_policies.parquet"
WEIGHT_COL = None  # o "occurrences" si lo tienes

USE_TEMPLATE_HOT = True
TEMPLATE_COL = "template"  # ya alias a 'orig_tpl'
PCFG_TOPK = 200
PCFG_MINSHARE = 0.005

SCR_COUNT = 50
SCR_DATASETS = 2
HASH_PREFIX = 8

# === 1) Prepara el DF exactamente como el sweep ===

df = load_inputs(PATH_MAIN, None)
df = normalize_columns(df)

if USE_TEMPLATE_HOT:
    df, tpl_info = add_template_hot_flag(
        df,
        PolicyConfig(
            use_template_hot=True,
            template_col=TEMPLATE_COL,
            template_topk=PCFG_TOPK,
            template_minshare=PCFG_MINSHARE,
            weight_col=WEIGHT_COL,
        ),
    )

scr_cfg = ScreeningConfig(
    threshold_count=SCR_COUNT,
    threshold_datasets=SCR_DATASETS,
    hash_prefix_len=HASH_PREFIX,
)
df = add_privacy_and_flags(df, scr_cfg)
df, _ = compute_screening_flags(df, scr_cfg, weight_col=WEIGHT_COL)

# Si tienes perplexity y quieres chequear benefit_high:
if "perplexity" in df.columns and "risk_band" not in df.columns:
    df = compute_risk_bands(df)

# === 2) Carga el sweep resultante ===
swdf = pd.read_parquet(PATH_SWEEP)

# Sanity básicos
assert len(swdf) > 0, "Sweep vacío"
assert int(swdf["before_count"].iloc[0]) == len(df), (
    "before_count no coincide con len(df)"
)


# === 3) Recalcula y compara por enteros (±1 de tolerancia) ===
def series_or_false(s, cond):
    return s if cond else pd.Series(False, dtype=bool, index=df.index)


def recompute_row(row):
    ml, sg = int(row["minlen"]), int(row["suffix_ge"])
    by, us, ut = (
        bool(row["block_year"]),
        bool(row["use_screening"]),
        bool(row["use_template"]),
    )

    viol_minlen = df["length"] < ml
    viol_suffix = df["suffix_digits_len"].fillna(0) >= sg
    viol_year = series_or_false(df["has_year"].fillna(False).astype(bool), by)
    viol_screen = series_or_false(
        df.get("seen_in_breaches", pd.Series(False, index=df.index))
        .fillna(False)
        .astype(bool),
        us,
    )
    viol_tpl = series_or_false(
        df.get("template_hot", pd.Series(False, index=df.index))
        .fillna(False)
        .astype(bool),
        ut,
    )

    combined = viol_minlen | viol_suffix | viol_year | viol_screen | viol_tpl

    out = {
        "count_any": int(combined.sum()),
        "count_minlen": int(viol_minlen.sum()),
        "count_suffix": int(viol_suffix.sum()),
        "count_year": int(viol_year.sum()),
        "count_screening": int(viol_screen.sum()),
        "count_template": int(viol_tpl.sum()),
        "after_allow": int((~combined).sum()),
    }
    if "risk_band" in df.columns:
        high_mask = df["risk_band"].astype(str).eq("high")
        out["count_benefit_high"] = int((combined & high_mask).sum())
    return out


N = min(50, len(swdf))
sample = swdf.sample(N, random_state=42).reset_index(drop=True)
recomp = sample.apply(recompute_row, axis=1, result_type="expand")

total = len(df)
# Convertir porcentajes del sweep a enteros comparables
to_int = lambda x: int(round(float(x) * total))

checks = [
    ("affected_any", "count_any"),
    ("affected_minlen", "count_minlen"),
    ("affected_suffix", "count_suffix"),
    ("affected_year", "count_year"),
    ("affected_screening", "count_screening"),
    ("affected_template", "count_template"),
]

for col_pct, col_cnt in checks:
    if col_pct not in sample.columns:
        continue
    sweep_cnt = sample[col_pct].astype(float).apply(to_int)
    diff = (sweep_cnt - recomp[col_cnt]).abs()
    worst = int(diff.max())
    print(f"{col_pct} worst_count_diff: {worst}")
    assert worst <= 1, f"Mismatch en {col_pct}: diff máx {worst} (>1)"

# after_allow exacto
diff_after = (sample["after_allow"].astype(int) - recomp["after_allow"]).abs()
print("after_allow worst_diff:", int(diff_after.max()))
assert int(diff_after.max()) == 0, "after_allow no coincide exactamente"

print("✓ Verificación OK con tolerancia por recuento (±1)")
