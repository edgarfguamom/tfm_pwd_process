import pandas as pd
import utils

tr = pd.read_parquet(utils.get_route() / "evidences" / "markov" / "train.parquet")
te = pd.read_parquet(utils.get_route() / "evidences" / "markov" / "test.parquet")
print("train", len(tr), "test", len(te))
for df, name in [(tr, "train"), (te, "test")]:
    if "pass_type" in df.columns:
        print(name, "plaintext %", (df["pass_type"] == "plaintext").mean())
    print(name, "len mean", df["length"].mean())
