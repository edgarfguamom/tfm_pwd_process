import argparse
import json
from pathlib import Path
import pandas as pd


PERCENT_COLS = [
    "with_year_all",
    "with_digit_suffix_all",
    "coverage_mass_at_10_test",
    "coverage_mass_at_100_test",
    "coverage_mass_at_1000_test",
    "coverage_mass_at_10_test_pcfg",
    "coverage_mass_at_100_test_pcfg",
    "coverage_mass_at_1000_test_pcfg",
    "coverage_tpl_at_10",
    "coverage_tpl_at_100",
    "coverage_tpl_at_1000",
]

MEAN_COLS = [
    "length_mean_all",
]


def weighted_mean(series, weights):
    if series.isnull().all():
        return None
    m = (series * weights).sum()
    w = weights[series.notnull()].sum()
    return (m / w) if w > 0 else None


def load_policy_effects(policy_path: Path):
    """
    Espera estructura tipo lista de objetos:
    {"domain":"acme.com","total":23,"affected":0.875}
    Devuelve tasa global ponderada por total.
    """
    if not policy_path or not policy_path.exists():
        return None

    data = json.loads(policy_path.read_text(encoding="utf-8"))
    # Puede venir como lista o dict con key principal; intenta ambos
    if isinstance(data, dict):
        if "items" in data and isinstance(data["items"], list):
            rows = data["items"]
        else:
            # intenta ver si es ya una lista "aplanada" embebida
            rows = [v for v in data.values() if isinstance(v, list)]
            rows = rows[0] if rows else []
    elif isinstance(data, list):
        rows = data
    else:
        rows = []

    if not rows:
        return None

    df = pd.DataFrame(rows)
    if not {"total", "affected"}.issubset(df.columns):
        return None

    df = df[pd.to_numeric(df["total"], errors="coerce").notnull()]
    if df.empty:
        return None

    total = df["total"].sum()
    if total <= 0:
        return None

    rate = (df["affected"] * df["total"]).sum() / total
    return float(rate)


def extract_global_top_templates(facts_by_domain_path: Path, k=10):
    """
    Intenta construir un top global de plantillas a partir de facts_by_domain.jsonl,
    esperando entradas con metric == "top_templates" cuyo value sea
    lista de plantillas o pares [template, count]. Si no hay conteos, se hace
    una agregación por frecuencia de aparición.
    """
    if not facts_by_domain_path or not facts_by_domain_path.exists():
        return None

    tpl_counts = {}
    with facts_by_domain_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("metric") != "top_templates":
                continue
            val = obj.get("value")
            if not val:
                continue

            for item in val if isinstance(val, list) else []:
                if isinstance(item, str):
                    tpl = item
                    c = 1
                elif isinstance(item, dict) and "template" in item:
                    tpl = item["template"]
                    c = int(item.get("count", 1))
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    tpl = item[0]
                    c = int(item[1]) if str(item[1]).isdigit() else 1
                else:
                    continue
                tpl_counts[tpl] = tpl_counts.get(tpl, 0) + c

    if not tpl_counts:
        return None

    top = sorted(tpl_counts.items(), key=lambda x: x[1], reverse=True)[:k]
    return [tpl for tpl, _ in top]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--by-domain", required=True, help="Ruta a reports/by_domain_metrics.parquet"
    )
    ap.add_argument("--out", required=True, help="Ruta de salida facts_global.jsonl")
    ap.add_argument(
        "--policy-effects",
        default="",
        help="Ruta opcional a reports/policy_effects.json",
    )
    ap.add_argument(
        "--facts-by-domain",
        default="",
        help="Ruta opcional a facts/facts_by_domain.jsonl (para top_templates global)",
    )
    ap.add_argument(
        "--screening-stats",
        default="",
        help="Ruta opcional a reports/screening_stats.json (records_total)",
    )
    ap.add_argument("--topk-templates", type=int, default=10)
    args = ap.parse_args()

    by_domain_path = Path(args.by_domain)
    out_path = Path(args.out)
    policy_path = Path(args.policy_effects) if args.policy_effects else None
    fbd_path = Path(args.facts_by_domain) if args.facts_by_domain else None
    screening_path = Path(args.screening_stats) if args.screening_stats else None

    if not by_domain_path.exists():
        raise SystemExit(f"No existe el archivo: {by_domain_path}")

    df = pd.read_parquet(by_domain_path)

    # Validaciones mínimas
    needed_cols = {"domain", "n_all"}
    if not needed_cols.issubset(df.columns):
        raise SystemExit(
            f"Faltan columnas requeridas en {by_domain_path}: {needed_cols - set(df.columns)}"
        )

    df = df.copy()
    df["n_all"] = pd.to_numeric(df["n_all"], errors="coerce").fillna(0).astype("int64")
    df = df[df["n_all"] > 0]
    if df.empty:
        raise SystemExit("by_domain_metrics está vacío tras filtrar n_all > 0.")

    # Cálculo ponderado
    weights = df["n_all"]
    records_total = int(weights.sum())

    out_lines = []

    def emit(fid, value, dtype, source, notes=""):
        fact = {
            "id": fid,
            "scope": "global",
            "metric": fid.split("/", 1)[1] if "/" in fid else fid,
            "value": value,
            "dtype": dtype,
            "section": "Resumen|Cobertura|Patrones|Políticas|RRHH",
            "source": source,
            "notes": notes,
            "fmt": {
                "style": "percent"
                if dtype == "percent"
                else ("float" if dtype == "float" else "int")
            },
        }
        out_lines.append(json.dumps(fact, ensure_ascii=False))

    if screening_path and screening_path.exists():
        try:
            sdata = json.loads(screening_path.read_text(encoding="utf-8"))
            total_records_screen = int(sdata.get("total_records", records_total))
            emit(
                "glob/records_total",
                total_records_screen,
                "int",
                screening_path.name,
                "Preferido desde screening_stats.json",
            )
        except Exception:
            emit(
                "glob/records_total",
                records_total,
                "int",
                by_domain_path.name,
                "Fallback a suma de n_all",
            )
    else:
        emit(
            "glob/records_total",
            records_total,
            "int",
            by_domain_path.name,
            "Suma de n_all",
        )

    for col in MEAN_COLS:
        if col in df.columns:
            val = weighted_mean(pd.to_numeric(df[col], errors="coerce"), weights)
            if val is not None:
                emit(
                    f"glob/{col}",
                    float(val),
                    "float",
                    by_domain_path.name,
                    "Media ponderada por n_all",
                )

    for col in PERCENT_COLS:
        if col in df.columns:
            val = weighted_mean(pd.to_numeric(df[col], errors="coerce"), weights)
            if val is not None:
                vv = float(val)
                if vv < 0:
                    vv = 0.0
                if vv > 1:
                    vv = vv / 100.0 if vv > 1.0 and vv <= 100.0 else 1.0
                emit(
                    f"glob/{col}",
                    vv,
                    "percent",
                    by_domain_path.name,
                    "Promedio ponderado por n_all",
                )

    pol_rate = load_policy_effects(policy_path) if policy_path else None
    if pol_rate is not None:
        emit(
            "glob/policy_affected_rate",
            float(pol_rate),
            "percent",
            policy_path.name,
            "Tasa global ponderada por cuentas (policy_effects)",
        )

    top_tpl = (
        extract_global_top_templates(fbd_path, k=args.topk_templates)
        if fbd_path
        else None
    )
    if top_tpl:
        fact = {
            "id": "glob/top_templates",
            "scope": "global",
            "metric": "top_templates",
            "value": top_tpl,
            "dtype": "str",
            "section": "Patrones",
            "source": fbd_path.name if fbd_path else "N/A",
            "notes": f"Top-{len(top_tpl)} por agregación",
            "fmt": {"style": "list"},
        }
        out_lines.append(json.dumps(fact, ensure_ascii=False))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"OK: escrito {out_path} con {len(out_lines)} facts globales.")


if __name__ == "__main__":
    main()
