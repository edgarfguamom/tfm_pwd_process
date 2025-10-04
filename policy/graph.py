from pathlib import Path
import pandas as pd

# === Rutas (ajusta si hace falta) ===
REPORTS_DIR = Path("evidences/4_1_policy/reports")
CANDIDATES = [
    REPORTS_DIR / "sensitivity_for_recommend.parquet",
    REPORTS_DIR / "sensitivity_policies.parquet",
]
out_csv = REPORTS_DIR / "top10_policies_le_050.csv"

# === Parámetros del ranking ===
MAX_AFFECTED = 0.50  # tope de afectación global permitido
REQUIRE_TEMPLATE = False  # si quieres forzar que use plantillas, pon True
MINLEN_RANGE = None  # por ej. (8,10) para filtrar entre 8 y 10; o None para no filtrar

# === Carga ===
path = next((p for p in CANDIDATES if p.exists()), None)
if path is None:
    raise FileNotFoundError(f"No encontré ninguno de: {CANDIDATES}")
swdf = pd.read_parquet(path)

# sanity mínimo
needed = {"minlen", "suffix_ge", "affected_any", "benefit_high", "use_template"}
missing = needed - set(swdf.columns)
if missing:
    raise ValueError(f"Faltan columnas en el sweep: {missing}")

# === Métrica valor/ coste y filtros ===
swdf = swdf.copy()
swdf["vpc"] = swdf["benefit_high"].fillna(0.0) / (
    swdf["affected_any"].fillna(0.0) + 1e-9
)

mask = swdf["affected_any"] <= MAX_AFFECTED
if MINLEN_RANGE:
    lo, hi = MINLEN_RANGE
    mask &= (swdf["minlen"] >= lo) & (swdf["minlen"] <= hi)
if REQUIRE_TEMPLATE:
    mask &= swdf["use_template"].astype(bool)

cand = swdf.loc[mask].copy()
if cand.empty:
    raise SystemExit(
        f"No hay combinaciones con affected_any ≤ {MAX_AFFECTED}. "
        f"Prueba subir el tope o ampliar rangos de minlen/suffix."
    )

# === Orden de prioridad ===
order = ["benefit_high", "vpc", "affected_any", "use_template", "minlen", "suffix_ge"]
ascending = [False, False, True, False, False, False]

cols_show = [
    "minlen",
    "suffix_ge",
    "use_template",
    "block_year",
    "use_screening",
    "affected_any",
    "benefit_high",
    "vpc",
    "affected_minlen",
    "affected_suffix",
    "affected_year",
    "affected_template",
    "after_allow",
]
# Mantén solo columnas que existan
cols_show = [c for c in cols_show if c in cand.columns]

top10 = cand.sort_values(order, ascending=ascending).head(10).reset_index(drop=True)


# Formateo bonito
def pct(s):
    return (s * 100).map(lambda x: f"{x:,.2f}%")


fmt = top10.copy()
for c in [
    "affected_any",
    "benefit_high",
    "vpc",
    "affected_minlen",
    "affected_suffix",
    "affected_year",
    "affected_template",
]:
    if c in fmt.columns:
        fmt[c] = fmt[c].astype(float)
fmt_md = fmt[cols_show].copy()
for c in [
    "affected_any",
    "benefit_high",
    "vpc",
    "affected_minlen",
    "affected_suffix",
    "affected_year",
    "affected_template",
]:
    if c in fmt_md.columns:
        fmt_md[c] = pct(fmt_md[c])

# === Salidas ===
fmt[cols_show].to_csv(out_csv, index=False)
print(f"\nArchivo CSV → {out_csv}\n")

# Imprime en Markdown para pegar directo al TFM
print("### Top-10 políticas (affected_any ≤ {:.0f}%)\n".format(MAX_AFFECTED * 100))
print(fmt_md[cols_show].to_markdown(index=False))
