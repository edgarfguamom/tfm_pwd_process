import pandas as pd
import numpy as np
import re

PATH = "evidences/consolidated_after_cleanup.parquet"
PASSWORD_COL = "password_leet"
SPLIT_COL = "split"
DOMAIN_COL = "domain"

# --- CARGA ---
df = pd.read_parquet(PATH, engine="pyarrow")
assert PASSWORD_COL in df.columns, f"Falta {PASSWORD_COL}"
assert SPLIT_COL in df.columns, f"Falta {SPLIT_COL}"
assert DOMAIN_COL in df.columns, f"Falta {DOMAIN_COL}"

# --- FLAGS/FEATURES (vectores) ---
year_rx = re.compile(r"(19\d{2}|20\d{2})")
ends_rx = re.compile(r"(\d+)$")
symbol_rx = re.compile(r"[^a-z0-9]")  # asumiendo casefold: letras/dígitos/símbolos


def ends_with_digits_len(s: str) -> int:
    m = ends_rx.search(s)
    return len(m.group(1)) if m else 0


def max_run_len(s: str) -> int:
    if not s:
        return 0
    maxr, cur, prev = 1, 1, s[0]
    for ch in s[1:]:
        if ch == prev:
            cur += 1
            if cur > maxr:
                maxr = cur
        else:
            prev, cur = ch, 1
    return maxr


def bigram_diversity(s: str) -> float:
    n = len(s)
    if n <= 1:
        return 0.0
    bigrams = {s[i : i + 2] for i in range(n - 1)}
    return len(bigrams) / (n - 1)


# Calculadas vectorizadas (usa .map para funciones ligeras)
s = df[PASSWORD_COL].astype(str)
df["length"] = s.str.len()
df["has_year"] = s.map(lambda x: bool(year_rx.search(x)))
df["ends_with_digits_len"] = s.map(ends_with_digits_len)
df["has_symbol"] = s.map(lambda x: bool(symbol_rx.search(x)))
df["max_run"] = s.map(max_run_len)
df["bigram_div"] = s.map(bigram_diversity)


# --- MÉTRICAS por conjunto ---
def summarize(group: pd.DataFrame) -> pd.Series:
    return pd.Series(
        {
            "registros": len(group),
            "length_mediana": group["length"].median(),
            "length_p95": group["length"].quantile(0.95),
            "div_bigram_mediana": group["bigram_div"].median(),
            "div_bigram_p95": group["bigram_div"].quantile(0.95),
            "%_has_year": 100 * group["has_year"].mean(),
            "%_ends_with_digits_ge2": 100 * (group["ends_with_digits_len"] >= 2).mean(),
            "%_has_symbol": 100 * group["has_symbol"].mean(),
            "max_run_mediana": group["max_run"].median(),
            "max_run_p95": group["max_run"].quantile(0.95),
            "dominios_unicos": group[DOMAIN_COL].nunique(),
        }
    )


summary_global = summarize(df)
summary_train = summarize(df[df[SPLIT_COL] == "train"])
summary_test = summarize(df[df[SPLIT_COL] == "test"])

tabla = pd.DataFrame(
    [summary_global, summary_train, summary_test], index=["Global", "Train", "Test"]
)

# Formato bonito (2 decimales en %)
cols_pct = ["%_has_year", "%_ends_with_digits_ge2", "%_has_symbol"]
tabla_fmt = tabla.copy()
tabla_fmt[cols_pct] = tabla_fmt[cols_pct].applymap(lambda x: f"{x:.2f}%")
for c in [
    "length_mediana",
    "length_p95",
    "div_bigram_mediana",
    "div_bigram_p95",
    "max_run_mediana",
    "max_run_p95",
]:
    tabla_fmt[c] = tabla_fmt[c].apply(lambda x: f"{x:.2f}")

print(tabla_fmt)

# --- CHECKS de sanidad ---
n_global = len(df)
n_train = len(df[df[SPLIT_COL] == "train"])
n_test = len(df[df[SPLIT_COL] == "test"])
print(f"\nTamaños -> Global: {n_global:,} | Train: {n_train:,} | Test: {n_test:,}")

dom_train = set(df.loc[df[SPLIT_COL] == "train", DOMAIN_COL].unique())
dom_test = set(df.loc[df[SPLIT_COL] == "test", DOMAIN_COL].unique())
overlap = dom_train & dom_test
print(
    f"Dominios únicos -> Global: {df[DOMAIN_COL].nunique():,} | Train: {len(dom_train):,} | Test: {len(dom_test):,}"
)
print(f"Solapamiento de dominios entre splits: {len(overlap)} (debe ser 0)")

# --- EXPORTS ---
tabla.to_parquet("reports/tabla_3_3b_metrics.parquet")
tabla.to_csv("reports/tabla_3_3b_metrics.csv", index=True)

# LaTeX (por si lo pegas directo)
latex = (
    tabla.round(2)
    .rename_axis("Conjunto")
    .to_latex(float_format="%.2f", bold_rows=False)
)
with open("reports/tabla_3_3b_metrics.tex", "w") as f:
    f.write(latex)
