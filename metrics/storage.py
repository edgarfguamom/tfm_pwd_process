import json
import pandas as pd
import requests
from requests.auth import HTTPBasicAuth


def index_elasticsearch(
    docs_df: pd.DataFrame,
    es_url: str,
    es_user: str,
    es_pass: str,
    index_name: str = "password_facts",
    verify_certs: bool = True,
):
    mapping = {
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {
            "dynamic": "true",
            "properties": {
                "type": {"type": "keyword"},
                "domain": {"type": "keyword"},
                "n_all": {"type": "integer"},
                "length": {
                    "properties": {
                        "mean_all": {"type": "float"},
                        "median_all": {"type": "float"},
                        "p95_all": {"type": "float"},
                    }
                },
                "flags_pct": {
                    "properties": {
                        "with_year_all": {"type": "float"},
                        "with_digit_suffix_all": {"type": "float"},
                    }
                },
                "top_templates_all": {
                    "type": "nested",
                    "properties": {
                        "template": {"type": "keyword"},
                        "count": {"type": "integer"},
                        "pct": {"type": "float"},
                    },
                },
                "coverage": {"type": "object"},
            },
        },
    }

    auth = HTTPBasicAuth(es_user, es_pass)

    r = requests.head(f"{es_url}/{index_name}", auth=auth, verify=verify_certs)
    if r.status_code == 404:
        cr = requests.put(
            f"{es_url}/{index_name}", json=mapping, auth=auth, verify=verify_certs
        )
        cr.raise_for_status()

    def rows_to_docs():
        for _, r in docs_df.iterrows():
            cov = {
                k: float(r[k])
                for k in r.index
                if isinstance(k, str)
                and (
                    k.startswith("coverage_tpl_at_")
                    or k.startswith("coverage_mass_at_")
                )
                and pd.notna(r[k])
            }
            try:
                top_tpl = json.loads(r.get("top_templates_all") or "[]")
            except Exception:
                top_tpl = []

            yield {
                "type": "domain_kpis",
                "domain": r["domain"],
                "n_all": int(r.get("n_all", 0)) if pd.notna(r.get("n_all", 0)) else 0,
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
                "coverage": cov,
            }

    lines = []
    for d in rows_to_docs():
        meta = {"index": {"_index": index_name, "_id": f"{d['type']}::{d['domain']}"}}
        lines.append(json.dumps(meta))
        lines.append(json.dumps(d, ensure_ascii=False))
    payload = "\n".join(lines) + "\n"

    br = requests.post(
        f"{es_url}/_bulk",
        data=payload.encode("utf-8"),
        headers={"Content-Type": "application/x-ndjson"},
        auth=auth,
        verify=verify_certs,
    )
    br.raise_for_status()
    res = br.json()
    if res.get("errors"):
        failed = [it for it in res.get("items", []) if it.get("index", {}).get("error")]
        raise RuntimeError(
            f"Bulk indexing had errors: {failed[:3]} ... total={len(failed)}"
        )
