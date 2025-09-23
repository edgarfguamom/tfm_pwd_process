import argparse
import os
import pandas as pd
from metrics.metrics_to_fact import metrics_to_facts

# from metrics.index import index_elasticsearch
from metrics.storage import index_elasticsearch
from metrics.merge import merge_scores
from metrics.coverage import coverage_by_templates_df, coverage_mass_by_score_df
from metrics.kpi import compute_kpis_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        required=True,
        help="Parquet base Día 1 (incluye split, template, domain, etc.)",
    )
    ap.add_argument(
        "--markov-scores", default=None, help="Parquet con scores de Markov (TEST)"
    )
    ap.add_argument(
        "--markov-score-col",
        default="markov_logprob",
        help="Nombre de columna de score Markov en el parquet",
    )
    ap.add_argument(
        "--pcfg-scores", default=None, help="Parquet con scores de PCFG (TEST)"
    )
    ap.add_argument(
        "--pcfg-score-col",
        default="pcfg_logprob",
        help="Nombre de columna de score PCFG en el parquet",
    )
    ap.add_argument(
        "--coverage-n",
        nargs="+",
        type=int,
        default=[10, 100, 1000],
        help="Lista K para cobertura",
    )
    ap.add_argument(
        "--out-metrics", required=True, help="Ruta parquet de salida con métricas"
    )
    ap.add_argument(
        "--out-facts", required=True, help="Ruta JSONL de facts por dominio"
    )
    ap.add_argument("--es-url", default=None, help="Elasticsearch URL (opcional)")
    ap.add_argument("--es-user", default=None)
    ap.add_argument("--es-pass", default=None)
    ap.add_argument("--index", default="password_facts")
    ap.add_argument("--verify-certs", action="store_true")
    args = ap.parse_args()

    # Carga base y merge de scores
    base = pd.read_parquet(args.input)
    if "domain" not in base.columns:
        raise ValueError("La tabla base debe incluir columna 'domain'.")
    df = merge_scores(
        base,
        markov_path=args.markov_scores,
        markov_score_col=args.markov_score_col,
        pcfg_path=args.pcfg_scores,
        pcfg_score_col=args.pcfg_score_col,
    )

    # 1) KPIs ALL
    metrics_all = compute_kpis_all(df)

    # 2) Cobertura por plantillas (ALL)
    cov_tpl = coverage_by_templates_df(df, K_list=tuple(args.coverage_n))

    # 3) Cobertura por masa (TEST) Markov / PCFG (maneja -inf)
    cov_mass_frames = []

    if "score_markov" in df.columns:
        cov_mass_markov = coverage_mass_by_score_df(
            df,
            score_col="score_markov",
            K_list=tuple(args.coverage_n),
            split_col="split",
            test_value="test",
            is_logprob=True,
            out_suffix="_test",
        )
        cov_mass_frames.append(cov_mass_markov)

    if "pcfg_logprob" in df.columns:
        cov_mass_pcfg = coverage_mass_by_score_df(
            df,
            score_col="pcfg_logprob",
            K_list=tuple(args.coverage_n),
            split_col="split",
            test_value="test",
            is_logprob=True,
            out_suffix="_test_pcfg",
        )
        cov_mass_frames.append(cov_mass_pcfg)

    # Merge final
    out = metrics_all.merge(cov_tpl, on="domain", how="left")
    for covf in cov_mass_frames:
        out = out.merge(covf, on="domain", how="left")

    os.makedirs(os.path.dirname(args.out_metrics), exist_ok=True)
    out.to_parquet(args.out_metrics, index=False)

    # Facts
    metrics_to_facts(out, args.out_facts)

    # Indexación ES (opcional)
    if args.es_url and args.es_user and args.es_pass:
        try:
            index_elasticsearch(
                out,
                args.es_url,
                args.es_user,
                args.es_pass,
                index_name=args.index,
                verify_certs=args.verify_certs,
            )
            print(f"[OK] Indexado en ES -> índice '{args.index}'")
        except Exception as e:
            print(f"[WARN] Falló la indexación ES: {e}")

    print(f"[OK] {args.out_metrics}  &&  {args.out_facts}")


if __name__ == "__main__":
    main()
