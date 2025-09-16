import math, pandas as pd, json
from utils import get_route


for n in [4, 5, 6]:
    p = get_route() / "evidences/processed_markov"
    df = pd.read_parquet(f"{p}/test_markov_score_n{n}.parquet")
    avg_lp_w = (
        df["markov_logprob"].astype("float64").sum() / df["T"].astype("int64").sum()
    )
    pp_w = math.exp(-avg_lp_w)
    print(f"n={n}  avg_logprob_char(weigthed)={avg_lp_w:.8f}   PP_weighted={pp_w:.8f}")
    print(df[["markov_logprob", "T", "avg_logprob_char", "perplexity"]].head(3))


# import pickle, json
#
# p = get_route() / "processing/models"
# pkl = p / "markov_ngram_n4.pkl"
# data = pickle.load(open(pkl, "rb"))
#
# V = data["model"]["V"]
# n_ctx = sum(data["model"]["ctx_counts"].values())
# n_ng = sum(data["model"]["ng_counts"].values())
# print("Vocab V=", V, " #ctx_counts sum=", n_ctx, " #ng_counts sum=", n_ng)
#
# print("config:", json.dumps(data["config"], indent=2))
#
# print("Primer check")
# p = get_route()
# df = pd.read_parquet(p / "evidences/markov_data/train.parquet")
# print(df.head(1).to_dict())
# print("password_leet existe:", "password_leet" in df.columns)
# lens = df["password_leet"].astype(str).str.len()
# print(
#     "filas:",
#     len(df),
#     "chars_totales:",
#     int(lens.sum()),
#     "vacias:",
#     int((lens == 0).sum()),
# )
#
# print("segundo check")
#
# file = p / "processing/models/markov_ngram_n4.pkl"
# data = pickle.load(open(str(file), "rb"))  # o n=5/6
# V = data["model"]["V"]
# n_ctx = sum(data["model"]["ctx_counts"].values())
# n_ng = sum(data["model"]["ng_counts"].values())
# print("V=", V, " #ctx_sum=", n_ctx, " #ng_sum=", n_ng)
# print("config_guardada:", json.dumps(data["config"], indent=2))
#


def test_cargo():
    import pickle, json, math, pandas as pd

    f = get_route()

    PKL = f / "processing/models/markov_ngram_n6.pkl"  # ajusta a tu modelo
    CFG = f / "processing/configs/markov_config_n6.json"  # ajusta a tu config
    TEST = f / "evidences/markov_data/test.parquet"  # ajusta si es otro

    data = pickle.load(open(PKL, "rb"))
    cfg = json.loads(open(CFG, "r", encoding="utf-8").read())

    ng_counts = data["model"]["ng_counts"]
    ctx_counts = data["model"]["ctx_counts"]
    V = int(data["model"]["V"])
    n = int(cfg["n"])
    alpha = float(cfg["alpha"])
    st = cfg["start_token"]
    en = cfg["end_token"]

    df = pd.read_parquet(TEST)
    text = str(df.iloc[0][cfg["field"]])

    seq = [st] * (n - 1) + list(text) + [en]
    print("texto:", text, "len=", len(text), "V=", V, "n=", n, "alpha=", alpha)
    tot = 0.0
    T = 0
    for i in range(min(8, len(seq) - n + 1)):
        ctx = tuple(seq[i : i + n - 1])
        tok = seq[i + n - 1]
        c_ct = ng_counts.get((ctx, tok), 0)
        c_ctx = ctx_counts.get(ctx, 0)
        p = (c_ct + alpha) / (c_ctx + alpha * V)
        p = max(p, 1e-300)
        lp = math.log(p)
        tot += lp
        T += 1
        print(
            f"step={i} c_ctx={c_ctx} c_ct={c_ct} tok={repr(tok)} p={p:.6f} logp={lp:.6f}"
        )
    avg = tot / max(T, 1)
    print(f"avg_logprob_char={avg:.6f} PP={math.exp(-avg):.3f} T_steps={T}")


test_cargo()
