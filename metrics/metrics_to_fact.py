import os
import json
import pandas as pd


def metrics_to_facts(metrics_df: pd.DataFrame, include_coverage=True):
    """
    Un fact por dominio, pensado para un índice único "password_facts".
    """
    facts = []
    for _, r in metrics_df.iterrows():
        top_templates = []
        try:
            top_templates = json.loads(r.get("top_templates") or "[]")
        except Exception:
            top_templates = []

        doc = {
            "type": "domain_kpis",
            "domain": r["domain"],
            "n_passwords": int(r["n_passwords"]),
            "length": {
                "mean": r.get("length_mean"),
                "median": r.get("length_median"),
                "p95": r.get("length_p95"),
            },
            "flags_pct": {
                "with_year": r.get("pct_with_year", 0.0),
                "with_digit_suffix": r.get("pct_with_digit_suffix", 0.0),
            },
            "top_templates": top_templates,  # lista de {template,count,pct}
        }

        if include_coverage:
            for col in list(r.index):
                if str(col).startswith("coverage_at_"):
                    doc.setdefault("coverage", {})[col] = r[col]

        facts.append(doc)
    return facts


def write_jsonl(path: str, docs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
