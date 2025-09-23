import json
import requests
from requests.auth import HTTPBasicAuth

from haystack_integrations.document_stores.elasticsearch import (
    ElasticsearchDocumentStore,
)

from haystack import Document


def index_elasticsearch(
    docs, index_name: str, es_url: str, es_user: str, es_pass: str, verify_certs=True
):
    """
    Indexación mínima sin dependencias grandes (usa requests si no tienes el cliente oficial).
    Si tienes 'elasticsearch' python, puedes cambiar por helpers.bulk.
    """

    # Crea índice con mapeo sencillo si no existe
    mapping = {
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {
            "dynamic": "true",
            "properties": {
                "type": {"type": "keyword"},
                "domain": {"type": "keyword"},
                "n_passwords": {"type": "integer"},
                "length": {
                    "properties": {
                        "mean": {"type": "float"},
                        "median": {"type": "float"},
                        "p95": {"type": "float"},
                    }
                },
                "flags_pct": {
                    "properties": {
                        "with_year": {"type": "float"},
                        "with_digit_suffix": {"type": "float"},
                    }
                },
                "top_templates": {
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

    # Bulk
    def _bulk_payload():
        for d in docs:
            meta = {
                "index": {"_index": index_name, "_id": f"{d['type']}::{d['domain']}"}
            }
            yield json.dumps(meta)
            yield json.dumps(d, ensure_ascii=False)

    payload = "\n".join(list(_bulk_payload())) + "\n"
    br = requests.post(
        f"{es_url}/_bulk",
        data=payload.encode("utf-8"),
        headers={"Content-Type": "application/x-ndjson"},
        auth=auth,
        verify=verify_certs,
    )
    br.raise_for_status()

    # Lgos para control de errores
    res = br.json()
    if res.get("errors"):
        failed = [it for it in res.get("items", []) if it.get("index", {}).get("error")]
        raise RuntimeError(
            f"Bulk indexing had errors: {failed[:3]} ... total={len(failed)}"
        )


def index_haystack(
    docs, index_name: str, es_url: str, es_user: str, es_pass: str, verify_certs=True
):
    """
    Alternativa con Haystack (si ya lo usas en el proyecto).
    Emite documentos con meta para filtrar por dominio.
    """

    store = ElasticsearchDocumentStore(
        host=es_url.replace("https://", "").replace("http://", "").split(":")[0],
        port=int(es_url.rsplit(":", 1)[-1].split("/")[0]),
        username=es_user,
        password=es_pass,
        scheme="https" if es_url.startswith("https") else "http",
        index=index_name,
        verify_certs=verify_certs,
        create_index=True,
    )

    hs_docs = []
    for d in docs:
        text_parts = [
            f"KPIs del dominio {d['domain']}",
            f"Contraseñas: {d['n_passwords']}",
            f"Longitud (media/mediana/p95): {d['length']['mean']}/{d['length']['median']}/{d['length']['p95']}",
            f"% con año: {d['flags_pct']['with_year']:.3f}",
            f"% con sufijo dígitos: {d['flags_pct']['with_digit_suffix']:.3f}",
        ]
        if "coverage" in d and d["coverage"]:
            cov_txt = ", ".join([f"{k}={v:.3f}" for k, v in d["coverage"].items()])
            text_parts.append(f"Cobertura: {cov_txt}")
        content = "\n".join(text_parts)

        hs_docs.append(
            Document(
                id=f"{d['type']}::{d['domain']}",
                content=content,
                meta={
                    "domain": d["domain"],
                    "type": d["type"],
                    **({"coverage": d["coverage"]} if "coverage" in d else {}),
                },
            )
        )
    store.write_documents(hs_docs)
