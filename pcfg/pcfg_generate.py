import argparse
import json
import math
import heapq
import os
import pandas as pd
from utils import get_route


def load_model(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_template(t):
    # "L+ D+ S+" -> ["L", "D", "S"]
    return [x.replace("+", "") for x in t.split() if x]


def k_best_product(lists, K):
    """
    lists: [ [(item, logprob), ...], [(item, logprob), ...], ...] cada lista ordenada desc por logprob
    return top-K combinations as (items[], sum_logprob)
    """
    # indices en cada lista
    init = tuple([0] * len(lists))

    def combo(ixs):
        items, lp = [], 0.0
        for i, idx in enumerate(ixs):
            tok, lpi = lists[i][idx]
            items.append(tok)
            lp += lpi
        return items, lp

    heap = []
    seen = set()
    items, lp = combo(init)
    heapq.heappush(heap, (-(lp), init, items))
    seen.add(init)

    out = []
    while heap and len(out) < K:
        neg_lp, ixs, items = heapq.heappop(heap)
        out.append((items, -neg_lp))
        # expand
        for j in range(len(lists)):
            nxt = list(ixs)
            nxt[j] += 1
            nxt = tuple(nxt)
            if nxt[j] < len(lists[j]) and nxt not in seen:
                its, lp2 = combo(nxt)
                heapq.heappush(heap, (-(lp2), nxt, its))
                seen.add(nxt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--top-templates", type=int, default=100)
    ap.add_argument("--per-bucket-topM", type=int, default=100)
    ap.add_argument(
        "--max-per-template", type=int, default=5000, help="K por plantilla (k-best)"
    )
    ap.add_argument(
        "--out-guesses", default="evidences/processed_pcfg/pcfg_topk.parquet"
    )
    args = ap.parse_args()

    model_r = get_route() / str(args.model)
    out_file = get_route() / str(args.out_guesses)

    os.makedirs(os.path.dirname(args.out_guesses), exist_ok=True)

    model = load_model(model_r)
    templates = model["templates"][: args.top_templates]
    emissions = model["emissions"]

    rows = []
    for t in templates:
        tname = t["template"]
        parts = parse_template(tname)
        lists = []
        ok = True
        for part in parts:
            cls = part
            cands = []
            bucket_totals = model.get("bucket_totals", {})
            cls_buckets = [
                (k, v) for k, v in bucket_totals.items() if k.startswith(f"{cls}:")
            ]
            cls_buckets.sort(key=lambda kv: kv[1], reverse=True)
            cls_buckets = cls_buckets[:5]
            for key, _cnt in cls_buckets:
                arr = emissions.get(key, [])[: args.per_bucket_topM]
                for d in arr:
                    cands.append((d["token"], d["logprob"]))
            if not cands:
                ok = False
                break
            cands.sort(key=lambda x: x[1], reverse=True)
            lists.append(cands[: args.per_bucket_topM])
        if not ok or not lists:
            continue
        combos = k_best_product(lists, args.max_per_template)
        for toks, lp_emit in combos:
            pwd = "".join(toks)
            total_lp = math.log(t["prob"]) + lp_emit
            rows.append({"template": tname, "password": pwd, "logprob": total_lp})

    df = pd.DataFrame(rows)
    if df.empty:
        pd.DataFrame(columns=["template", "password", "logprob"]).to_parquet(
            args.out_guesses, index=False
        )
        return

    df.sort_values("logprob", ascending=False, inplace=True)
    df = df.drop_duplicates(subset=["password"], keep="first")
    df.to_parquet(out_file, index=False)


if __name__ == "__main__":
    main()
