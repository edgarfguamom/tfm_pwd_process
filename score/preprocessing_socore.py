import pandas as pd
import os

DIR = "evidences/1_5_train_test_data"
PATH = os.path.join(DIR, "preprocessed_with_split.parquet")
TPL_COL = "orig_tpl"
SPLIT_COL = "split"
DOMAIN_COL = "domain"
TOPN = 20
K_ANON = 10
OUTDIR = "score/preprocessing"
os.makedirs(OUTDIR, exist_ok=True)

df = pd.read_parquet(PATH)

for col in [TPL_COL, SPLIT_COL, DOMAIN_COL]:
    assert col in df.columns, f"Falta columna requerida: {col}"


def topk_templates(sub: pd.DataFrame, label: str):
    total = len(sub)
    cnt = (
        sub[TPL_COL]
        .value_counts(dropna=False)
        .reset_index(name="freq")
        .rename(columns={TPL_COL: "Plantilla"})
    )
    cnt["%"] = 100 * cnt["freq"] / total
    cnt = cnt.loc[cnt["freq"] >= K_ANON].head(TOPN).reset_index(drop=True)
    cnt.insert(0, "conjunto", label)
    return cnt, total


# Global
global_tbl, N_global = topk_templates(df, "Global")
global_tbl.to_csv(f"{OUTDIR}/top20_templates_global.csv", index=False)
global_tbl.to_parquet(f"{OUTDIR}/top20_templates_global.parquet", index=False)

# LaTeX global
latex_global = (
    global_tbl.copy()
    .assign(**{"%": lambda d: d["%"].round(2)})[["Plantilla", "freq", "%"]]
    .rename(columns={"freq": "Frecuencia"})
    .to_latex(index=False, float_format="%.2f")
)
with open(f"{OUTDIR}/top20_templates_global.tex", "w") as f:
    f.write(latex_global)

# Por split
tables = []
for split_name, sub in df.groupby(SPLIT_COL, dropna=False):
    t, N = topk_templates(sub, split_name)
    t.to_csv(f"{OUTDIR}/top20_templates_{split_name}.csv", index=False)
    t.to_parquet(f"{OUTDIR}/top20_templates_{split_name}.parquet", index=False)
    tables.append(t)

# Combinado
combined = pd.concat([global_tbl] + tables, ignore_index=True)
combined.to_csv(f"{OUTDIR}/top20_templates_combined.csv", index=False)
combined.to_parquet(f"{OUTDIR}/top20_templates_combined.parquet", index=False)

latex_parts = []
for name in ["Global", "train", "test"]:
    part = (
        combined[combined["conjunto"] == name]
        .copy()
        .assign(**{"%": lambda d: d["%"].round(2)})[["Plantilla", "freq", "%"]]
        .rename(columns={"freq": "Frecuencia"})
        .to_latex(
            index=False,
            float_format="%.2f",
            caption=f"Top-20 de plantillas ({name})",
            label=f"tab:top20_tpl_{name}",
        )
    )
    latex_parts.append(part)
with open(f"{OUTDIR}/top20_templates_by_split.tex", "w") as f:
    f.write("\n\n".join(latex_parts))

# --- (Opcional) Por dominio: top-20 de cada dominio con k-anon y tamaño mínimo ---
DO_DOMAIN = False  # pon True si lo necesitas
MIN_DOMAIN_SIZE = 200  # solo dominios con al menos N registros

if DO_DOMAIN:
    out_rows = []
    for dom, sub in df.groupby(DOMAIN_COL):
        if len(sub) < MIN_DOMAIN_SIZE:
            continue
        tbl, _ = topk_templates(sub, dom)
        tbl.insert(0, "dominio", dom)
        out_rows.append(tbl)
    if out_rows:
        by_dom = pd.concat(out_rows, ignore_index=True)
        by_dom.to_csv(f"{OUTDIR}/top20_templates_by_domain.csv", index=False)
        by_dom.to_parquet(f"{OUTDIR}/top20_templates_by_domain.parquet", index=False)
        print(
            f"Guardado top-20 por dominio para {by_dom['dominio'].nunique()} dominios con >= {MIN_DOMAIN_SIZE} filas."
        )
    else:
        print(
            f"Sin dominios con al menos {MIN_DOMAIN_SIZE} filas para el top-20 por dominio."
        )
