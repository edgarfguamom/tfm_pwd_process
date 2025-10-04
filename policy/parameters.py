import argparse


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Aplicación de políticas en los archivos analizados"
    )
    ap.add_argument("--use-template-hot", action="store_true", default=False)
    ap.add_argument("--pcfg-topk", type=int, default=100)
    ap.add_argument("--pcfg-minshare", type=float, default=0.01)
    ap.add_argument("--pcfg-template-col", default="template")
    ap.add_argument(
        "--weight-col",
        default=None,
        help="Columna con el recuento/ocurrencias por fila",
    )

    sub = ap.add_subparsers(dest="cmd", required=True)
    ap.add_argument(
        "--min-domain-n",
        type=int,
        default=50,
        help="Tamaño mínimo por dominio para reportarlo",
    )
    ap.add_argument(
        "--no-etld1",
        action="store_true",
        help="No agrupar por eTLD+1 (usa dominio tal cual)",
    )

    # ----- run (pipeline estándar) -----
    run = sub.add_parser("run", help="Ejecuta screening + políticas + facts")
    run.add_argument("--input", required=True)
    run.add_argument("--markov", default=None)
    run.add_argument("--outdir", default=".")
    run.add_argument("--screen-threshold-count", type=int, default=50)
    run.add_argument("--screen-threshold-datasets", type=int, default=2)
    run.add_argument("--hash-prefix-len", type=int, default=8)
    run.add_argument("--minlen", type=int, default=12)
    run.add_argument("--block-year", action="store_true", default=True)
    run.add_argument("--no-block-year", dest="block_year", action="store_false")
    run.add_argument("--suffix-digits-ge", type=int, default=4)
    run.add_argument("--use-screening", action="store_true", default=True)
    run.add_argument("--no-use-screening", dest="use_screening", action="store_false")

    # ----- risk -----
    risk = sub.add_parser("risk", help="Calcula risk_score y risk_band")
    risk.add_argument("--input", required=True)
    risk.add_argument("--markov", default=None)
    risk.add_argument("--outdir", default=".")

    # ----- sweep -----
    sw = sub.add_parser("sweep", help="Barrido de políticas y sensibilidad")
    sw.add_argument("--input", required=True)
    sw.add_argument("--markov", default=None)
    sw.add_argument("--outdir", default=".")
    sw.add_argument("--minlen-min", type=int, default=8)
    sw.add_argument("--minlen-max", type=int, default=16)
    sw.add_argument("--suffix-min", type=int, default=2)
    sw.add_argument("--suffix-max", type=int, default=6)

    # ----- recommend -----
    rc = sub.add_parser(
        "recommend", help="Recomienda política mínima viable bajo un % máximo afectado"
    )
    rc.add_argument("--input", required=True)
    rc.add_argument("--markov", default=None)
    rc.add_argument("--outdir", default=".")
    rc.add_argument("--max-affected", type=float, default=0.35)
    rc.add_argument("--minlen-min", type=int, default=8)
    rc.add_argument("--minlen-max", type=int, default=16)
    rc.add_argument("--suffix-min", type=int, default=2)
    rc.add_argument("--suffix-max", type=int, default=6)
    rc.add_argument("--recommend-minlen-floor", type=int, default=9)
    rc.add_argument("--recommend-suffix-floor", type=int, default=6)

    return ap
