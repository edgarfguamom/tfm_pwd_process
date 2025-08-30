import math
import pandas as pd
import pickle
import json
import argparse
from collections import Counter, defaultdict

BOS, EOS = "^", "$"


class CharNGram:
    def __init__(self, n=5, alpha=0.5):
        self.n = n
        self.alpha = alpha
        self.ctx_counts = defaultdict(Counter)
        self.vocab = set()

    def _pad(self, s: str) -> str:
        return (BOS * (self.n - 1)) + s + EOS

    def fit(self, series):
        for s in series:
            s = str(s)
            self.vocab.update(list(s) + [EOS])
            ps = self._pad(s)
            for i in range(self.n - 1, len(ps)):
                ctx = ps[i - self.n + 1 : i]
                nxt = ps[i]
                self.ctx_counts[ctx][nxt] += 1

    def logprob(self, s: str) -> float:
        ps = self._pad(s)
        V = len(self.vocab) or 1
        lp = 0.0
        for i in range(self.n - 1, len(ps)):
            ctx = ps[i - self.n + 1 : i]
            nxt = ps[i]
            num = self.ctx_counts[ctx][nxt] + self.alpha
            den = sum(self.ctx_counts[ctx].values()) + self.alpha * V
            lp += math.log(num / den)
        return lp


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/processed/train.parquet")
    ap.add_argument("--col", default="password_leet")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--out", default="models/markov_ngram.pkl")
    args = ap.parse_args()

    df = pd.read_parquet(args.train)
    col = args.col if args.col in df.columns else "password_norm"
    model = CharNGram(n=args.n, alpha=args.alpha)
    model.fit(df[col].astype(str))

    with open(args.out, "wb") as f:
        pickle.dump(model, f)

    with open("reports/markov_vocab.json", "w") as f:
        json.dump(
            {
                "n": args.n,
                "alpha": args.alpha,
                "vocab_size": len(model.vocab),
                "contexts": len(model.ctx_counts),
            },
            f,
            indent=2,
        )
    print("OK ->", args.out)
