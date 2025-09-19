import argparse
import os
import pandas as pd
from metrics.metrics import compute_metrics
from metrics.metrics_to_fact import metrics_to_facts, write_jsonl
from metrics.index import index_elasticsearch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Parquet consolidado del Día 4")
    ap.add_argument(
        "--out-metrics", required=True, help="Ruta parquet de métricas por dominio"
    )
    ap.add_argument(
        "--out-facts", required=True, help="Ruta JSONL de facts por dominio"
    )
    ap.add_argument(
        "--compute-coverage",
        action="store_true",
        help="Calcular cobertura@N por dominio",
    )
    ap.add_argument(
        "--coverage-n",
        nargs="+",
        type=int,
        default=[10, 100, 1000],
        help="Lista de N para cobertura",
    )
    ap.add_argument(
        "--coverage-by",
        default="score_pcfg",
        help="Columna de score para ranking local",
    )
    ap.add_argument(
        "--es-url", default=None, help="URL de Elasticsearch (opcional para indexar)"
    )
    ap.add_argument("--es-user", default=None)
    ap.add_argument("--es-pass", default=None)
    ap.add_argument("--index", default="password_facts", help="Nombre de índice")
    ap.add_argument(
        "--verify-certs",
        action="store_true",
        help="Verificar certificados TLS (default: False)",
    )
    args = ap.parse_args()

    # Carga
    df = pd.read_parquet(args.input)
    # Dtypes útiles
    if "domain" in df.columns:
        df["domain"] = df["domain"].astype("string").fillna("")

    metrics = compute_metrics(
        df,
        coverage=args.compute_coverage,
        coverage_n=tuple(args.coverage_n),
        coverage_by=args.coverage_by,
    )

    # Salidas locales
    os.makedirs(os.path.dirname(args.out_metrics), exist_ok=True)
    metrics.to_parquet(args.out_metrics, index=False)

    facts = metrics_to_facts(metrics, include_coverage=args.compute_coverage)
    write_jsonl(args.out_facts, facts)

    # Indexación (opcional)
    if args.es_url and args.es_user and args.es_pass:
        try:
            index_elasticsearch(
                facts,
                args.index,
                args.es_url,
                args.es_user,
                args.es_pass,
                verify_certs=args.verify_certs,
            )
            # Si además usas Haystack, descomenta:
            # index_haystack(facts, args.index, args.es_url, args.es_user, args.es_pass, verify_certs=args.verify_certs)
            print(f"Indexación completada en '{args.index}'.")
        except Exception as e:
            print(f"[ERROR] Indexación ES: {e}")

    print(f"OK -> {args.out_metrics} / {args.out_facts}")


if __name__ == "__main__":
    main()
