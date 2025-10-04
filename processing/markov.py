from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from processing.logs import get_integrated_logger
from processing.utils import read_parquet_frame, save_parquet, save_json, load_config
from processing.model import MarkovNGram
from processing.metrics import compute_global_metrics
from processing.coverage import coverage_curve
import math
import pickle

LOGGER = get_integrated_logger()


def cmd_train(args):
    cfg = load_config(args.config)
    df = read_parquet_frame(args.train, cols=[cfg.field])
    LOGGER.info("Entrenando Markov n=%s alpha=%s campo=%s", cfg.n, cfg.alpha, cfg.field)
    LOGGER.info(
        "Train filas=%s chars_totales=%s",
        len(df),
        int(df[cfg.field].astype(str).str.len().sum()),
    )
    model = MarkovNGram(cfg).fit(df[cfg.field].astype(str).tolist())
    model.save(args.model)
    LOGGER.info("Modelo guardado en %s (V=%s)", args.model, model.V)
    print(f"Modelo guardado en {args.model} (V={model.V}, n={cfg.n}, α={cfg.alpha})")


def cmd_score(args):
    # model = MarkovNGram.load(args.model)
    cfg = load_config(args.config)
    df = read_parquet_frame(args.test)
    if cfg.field not in df.columns:
        raise SystemExit(f"El campo '{cfg.field}' no existe en {args.test}")

    texts = df[cfg.field].astype(str).tolist()

    data = pickle.load(open(args.model, "rb"))
    ng_counts = data["model"]["ng_counts"]
    ctx_counts = data["model"]["ctx_counts"]
    vocab = data["model"]["vocab"]
    V = int(data["model"]["V"])

    def logprob_one(t: str):
        s = "".join(ch if ch in vocab else cfg.unk_token for ch in (t or ""))
        seq = [cfg.start_token] * (cfg.n - 1) + list(s) + [cfg.end_token]
        total, T = 0.0, 0
        for i in range(len(seq) - cfg.n + 1):
            ctx = tuple(seq[i : i + cfg.n - 1])
            tok = seq[i + cfg.n - 1]
            c_ct = ng_counts.get((ctx, tok), 0)
            c_ctx = ctx_counts.get(ctx, 0)
            p = (c_ct + cfg.alpha) / (c_ctx + cfg.alpha * V)
            if p <= 0.0:
                p = 1e-300
            total += math.log(p) if cfg.log_base == "e" else math.log2(p)
            T += 1
        return total, T

    rows = []
    for t in texts:
        lp, T = logprob_one(t)
        avg_lp = lp / max(T, 1)
        perp = math.exp(-avg_lp) if cfg.log_base == "e" else 2 ** (-avg_lp)
        rows.append(
            {
                "markov_logprob": lp,
                "T": T,
                "avg_logprob_char": avg_lp,
                "perplexity": perp,
            }
        )
    out = pd.DataFrame(rows)
    for col in ["password_id", "dataset_id"]:
        if col in df.columns:
            out[col] = df[col].astype("string")
    out["length"] = df[cfg.field].astype(str).str.len().astype("int64")
    out = out.astype(
        {
            "markov_logprob": "float64",
            "T": "int64",
            "avg_logprob_char": "float64",
            "perplexity": "float64",
        }
    )
    try:
        print("try")
        avg_lp_w = float(out["markov_logprob"].sum()) / max(int(out["T"].sum()), 1)

        LOGGER.info(
            "Debug score: avg_logp_w=%.6f  PP=%.3f  (filas=%d)",
            avg_lp_w,
            math.exp(-avg_lp_w),
            len(out),
        )
    except Exception as e:
        print("error")
        LOGGER.warning("Debug score no calculado: %s", e)

    LOGGER.info(
        "[debug] args.out=%r  is_dir=%s  exists=%s",
        args.out,
        Path(args.out).is_dir(),
        Path(args.out).exists(),
    )
    save_parquet(out, args.out)
    LOGGER.info("Scores escritos en %s (filas=%s)", args.out, len(out))
    print(f"Puntajes guardados en {args.out} ({len(out)} filas)")


def cmd_metrics(args):
    cfg = load_config(args.config)
    scores = read_parquet_frame(args.scores)
    m = compute_global_metrics(
        scores, cfg, getattr(args, "train_path", None), getattr(args, "test_path", None)
    )
    save_json(m, args.out)
    LOGGER.info(
        "Métricas en %s :: PP=%.4f avg_logp=%.6f chars=%s",
        args.out,
        m["perplexity"],
        m["avg_logprob_char"],
        m["total_chars_scored"],
    )
    print(f"Métricas en {args.out}")


def cmd_coverage(args):
    cfg = load_config(args.config)
    coverage_curve(args.train, args.test, cfg, args.out_csv, args.out_png)
    LOGGER.info("Cobertura CSV/PNG escritos: %s / %s", args.out_csv, args.out_png)
    print(f"Cobertura: {args.out_csv}, {args.out_png}")


def main():
    p = argparse.ArgumentParser("markov_baseline")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--train", required=True)
    t.add_argument("--config", required=True)
    t.add_argument("--model", required=True)
    t.set_defaults(func=cmd_train)

    s = sub.add_parser("score")
    s.add_argument("--test", required=True)
    s.add_argument("--config", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_score)

    m = sub.add_parser("metrics")
    m.add_argument("--scores", required=True)
    m.add_argument("--config", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--train-path", dest="train_path")
    m.add_argument("--test-path", dest="test_path")
    m.set_defaults(func=cmd_metrics)

    c = sub.add_parser("coverage")
    c.add_argument("--train", required=True)
    c.add_argument("--test", required=True)
    c.add_argument("--config", required=True)
    c.add_argument("--out-csv", required=True)
    c.add_argument("--out-png", required=True)
    c.set_defaults(func=cmd_coverage)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
