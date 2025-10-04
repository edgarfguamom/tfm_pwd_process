import os, json, itertools as it
import pandas as pd
import re

BASE_PARQUET = "evidences/1_5_train_test_data/passwords_enriched.parquet"
METRICS_PQ = "evidences/5_metrics/by_domain_metrics.parquet"
FACTS_JSONL = "evidences/5_metrics/facts/facts_by_domain.jsonl"


def ok(cond, msg):
    print(("PASS" if cond else "FAIL"), "-", msg)
    return cond


def coverage_by_templates_df(df, K_list=(10, 100, 1000)):
    rows = []
    for dom, g in df.groupby("domain", dropna=False):
        r = {"domain": "" if pd.isna(dom) else dom}
        s = g.get("template")
        if s is None or s.isna().all():
            for K in K_list:
                r[f"coverage_tpl_at_{K}"] = 0.0
        else:
            vc = s.dropna().astype(str).value_counts()
            n = len(g)  # <-- clave
            cum = vc.cumsum()
            for K in K_list:
                covered = int(cum.iloc[: min(K, len(cum))].sum()) if n else 0
                r[f"coverage_tpl_at_{K}"] = (covered / n) if n else 0.0
        rows.append(r)
    out = pd.DataFrame(rows)
    # clip por seguridad
    for K in K_list:
        out[f"coverage_tpl_at_{K}"] = out[f"coverage_tpl_at_{K}"].clip(0, 1)
    return out


# 1) Archivos
ok(
    os.path.exists(METRICS_PQ) and os.path.getsize(METRICS_PQ) > 0,
    "by_domain_metrics.parquet existe y >0 KB",
)
ok(
    os.path.exists(FACTS_JSONL) and os.path.getsize(FACTS_JSONL) > 0,
    "facts_by_domain.jsonl existe y >0 KB",
)

m = pd.read_parquet(METRICS_PQ)
print("Filas metrics:", len(m), "Dominios únicos:", m["domain"].nunique())

ok(len(m) == m["domain"].nunique(), "1 fila por dominio (sin duplicados)")

# 2) Coincidencias con base
base = pd.read_parquet(BASE_PARQUET)
ok(int(m["n_all"].sum()) == len(base), f"suma(n_all) == total base ({len(base)})")

# 3) Columnas clave presentes
must_cols = [
    "n_all",
    "length_mean_all",
    "length_median_all",
    "length_p95_all",
    "with_year_all",
    "with_digit_suffix_all",
]
ok(all(c in m.columns for c in must_cols), "KPIs ALL presentes")

# 4) Coberturas en rango y monótonas
cov_cols = [c for c in m.columns if c.startswith("coverage_")]
rng_ok = True
for c in cov_cols:
    sub = m[c].dropna()
    if not sub.empty and ((sub < 0).any() or (sub > 1).any()):
        rng_ok = False
        print("Rango fuera [0,1]:", c)
ok(rng_ok, "Coberturas en [0,1]")


def check_monotony_by_family(df: pd.DataFrame) -> bool:
    """
    Comprueba monotonía creciente de cobertura por familia:
      - coverage_tpl_at_{K}
      - coverage_mass_at_{K}_test
      - coverage_mass_at_{K}_test_pcfg
    Devuelve True si todo OK.
    """
    cov_cols = [c for c in df.columns if c.startswith("coverage_")]
    # Agrupa columnas por familia usando regex
    fam_map = {}  # { family_key: {K: colname} }
    for c in cov_cols:
        m = re.match(r"^coverage_(tpl|mass)_at_(\d+)(?:_(.*))?$", c)
        if not m:
            continue
        typ, k_str, tail = (
            m.group(1),
            m.group(2),
            m.group(3),
        )  # tail puede ser None, 'test', 'test_pcfg', etc.
        family = f"{typ}" + (f"_{tail}" if tail else "")
        K = int(k_str)
        fam_map.setdefault(family, {})[K] = c

    all_ok = True
    for family, k2col in fam_map.items():
        Ks = sorted(k2col.keys())
        if len(Ks) < 2:
            continue
        for a, b in zip(Ks, Ks[1:]):
            col_a, col_b = k2col[a], k2col[b]
            sub = df[[col_a, col_b]].dropna()
            bad = sub[sub[col_b] + 1e-12 < sub[col_a]]
            if not bad.empty:
                print(
                    f"[Monotony FAIL] {family}: {col_a} > {col_b} en {len(bad)} filas"
                )
                all_ok = False
    return all_ok


ok_monotony = check_monotony_by_family(m)
print("Monotonía OK:", ok_monotony)

# 5) n_test ≤ n_all si existe
if "n_test" in m.columns:
    ok((m["n_test"].fillna(0) <= m["n_all"]).all(), "n_test ≤ n_all")

# 6) JSONL válido (muestra 5 líneas)
with open(FACTS_JSONL, "r", encoding="utf-8") as f:
    lines = list(it.islice(f, 5))
valid = True
for i, line in enumerate(lines, 1):
    try:
        json.loads(line)
    except Exception as e:
        valid = False
        print(f"Línea {i} JSON inválido:", e)
ok(valid, "Facts JSONL bien formado (5 primeras líneas)")

print("— Checks de Día 5 completados —")
