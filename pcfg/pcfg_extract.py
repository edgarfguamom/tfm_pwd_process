import argparse
import json
import math
import os
from matplotlib.artist import get
import regex as re
from collections import Counter, defaultdict
import pandas as pd
from pcfg.utils import split_runs, read_any
from utils import get_route


def learn_pcfg(
    df: pd.DataFrame,
    col_pwd: str,
    alpha_temp=0.1,
    alpha_emit=0.1,
    max_emit_per_bucket=500,
):
    templ_counter = Counter()
    emit_counter = Counter()
    bucket_counter = Counter()

    for s in df[col_pwd].astype(str):
        runs = split_runs(s)
        if not runs:
            continue
        templ = " ".join([f"{c}+" for c, _ in runs])
        templ_counter[templ] += 1
        for c, tok in runs:
            L = len(tok)
            emit_counter[(c, L, tok)] += 1
            bucket_counter[(c, L)] += 1

    total_pw = sum(templ_counter.values())

    templates = []
    Vt = len(templ_counter)
    for t, cnt in templ_counter.items():
        p = (cnt + alpha_temp) / (total_pw + alpha_temp * Vt)
        templates.append(
            {"template": t, "count": cnt, "prob": p, "logprob": math.log(p)}
        )

    emissions = defaultdict(list)
    by_bucket = defaultdict(list)
    for (c, L, tok), cnt in emit_counter.items():
        by_bucket[(c, L)].append((tok, cnt))

    for bucket, arr in by_bucket.items():
        B = bucket_counter[bucket]
        Vb = len(arr)
        arr.sort(key=lambda x: x[1], reverse=True)
        if max_emit_per_bucket is not None:
            arr = arr[:max_emit_per_bucket]
        for tok, cnt in arr:
            p = (cnt + alpha_emit) / (B + alpha_emit * Vb)
            emissions[bucket].append(
                {"token": tok, "count": cnt, "prob": p, "logprob": math.log(p)}
            )

    model = {
        "alpha_temp": alpha_temp,
        "alpha_emit": alpha_emit,
        "total_passwords": total_pw,
        "templates": sorted(templates, key=lambda d: d["prob"], reverse=True),
        "emissions": {f"{c}:{L}": v for (c, L), v in emissions.items()},
        "bucket_totals": {
            f"{c}:{L}": bucket_counter[(c, L)] for (c, L) in bucket_counter
        },
    }
    return model


def pcfg_logprob(model, s: str) -> float:
    runs = split_runs(s)
    if not runs:
        return float("-inf")
    templ = " ".join([f"{c}+" for c, _ in runs])
    # plantilla
    templ_index = {t["template"]: t for t in model["templates"]}
    trow = templ_index.get(templ)
    if not trow:
        return float("-inf")
    logp = trow["logprob"]
    # emisiones
    for c, tok in runs:
        L = len(tok)
        key = f"{c}:{L}"
        arr = model["emissions"].get(key, [])
        # map rápido
        local = {d["token"]: d for d in arr}
        erow = local.get(tok)
        if not erow:
            return float("-inf")
        logp += erow["logprob"]
    return logp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input", required=True, help="Parquet con contraseñas preprocesadas"
    )
    ap.add_argument("--password-col", default="password_leet")
    ap.add_argument(
        "--train-frac",
        type=float,
        default=0.8,
        help="default 0.8",
    )
    ap.add_argument("--alpha-temp", type=float, default=0.1)
    ap.add_argument("--alpha-emit", type=float, default=0.1)
    ap.add_argument("--max-emit-per-bucket", type=int, default=500)
    ap.add_argument("--out-model", default="evidences/models/pcfg_model.json")
    ap.add_argument(
        "--out-test-probs", default="evidences/processed_pcfg/pcfg_probs_test.parquet"
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(str(get_route()) + "evidences/pcfg_models", exist_ok=True)
    os.makedirs(str(get_route()) + "evidences/processed_pcfg", exist_ok=True)

    df = pd.read_parquet(args.input)
    print(df.columns)
    NEEDED = ["password_leet", "pass_type", "split", "password_id"]
    df = read_any(args.input, fields=NEEDED)

    if "split" not in df.columns:
        df = df.sample(frac=1.0, random_state=args.seed).copy()
        n_train = int(len(df) * args.train_frac)
        df["split"] = "train"
        df.loc[df.index[n_train:], "split"] = "test"

    train = df[df["split"] == "train"].copy()
    test = df[df["split"] == "test"].copy()

    model = learn_pcfg(
        train,
        args.password_col,
        alpha_temp=args.alpha_temp,
        alpha_emit=args.alpha_emit,
        max_emit_per_bucket=args.max_emit_per_bucket,
    )
    with open(args.out_model, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False)

    def score_row(s: str) -> float:
        try:
            return pcfg_logprob(model, s)
        except:
            return float("-inf")

    test = test.copy()
    test["pcfg_logprob"] = test[args.password_col].astype(str).map(score_row)
    test.to_parquet(args.out_test_probs, index=False)


if __name__ == "__main__":
    main()
