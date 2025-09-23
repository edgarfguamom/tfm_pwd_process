import os
import json
import pandas as pd


def metrics_to_facts(metrics_df: pd.DataFrame, path: str):
    import json, os

    os.makedirs(os.path.dirname(path), exist_ok=True)

    def _as_int(x, default=0):
        try:
            import pandas as pd

            return default if pd.isna(x) else int(x)
        except Exception:
            return default

    with open(path, "w", encoding="utf-8") as f:
        for _, r in metrics_df.iterrows():
            # Coberturas: recoge cualquier columna que empiece por estos prefijos
            coverage = {
                k: float(r[k])
                for k in r.index
                if isinstance(k, str)
                and (
                    k.startswith("coverage_tpl_at_")
                    or k.startswith("coverage_mass_at_")
                )
                and pd.notna(r[k])
            }

            # Top plantillas ALL (si viene como JSON en string)
            try:
                top_tpl = json.loads(r.get("top_templates_all") or "[]")
            except Exception:
                top_tpl = []

            doc = {
                "type": "domain_kpis",
                "domain": r["domain"],
                "n_all": _as_int(r.get("n_all", 0), 0),
                # Soporta ambos contadores si existen (Markov y/o PCFG) y no revienta si faltan
                "n_test": _as_int(r.get("n_test", 0), 0),
                "n_test_pcfg": _as_int(r.get("n_test_pcfg", 0), 0),
                "length": {
                    "mean_all": r.get("length_mean_all"),
                    "median_all": r.get("length_median_all"),
                    "p95_all": r.get("length_p95_all"),
                },
                "flags_pct": {
                    "with_year_all": r.get("with_year_all", 0.0),
                    "with_digit_suffix_all": r.get("with_digit_suffix_all", 0.0),
                },
                "top_templates_all": top_tpl,
                "coverage": coverage,
            }
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")


def write_jsonl(path: str, docs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
