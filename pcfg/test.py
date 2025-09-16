import pandas as pd
from utils import get_route
import numpy as np

# df = pd.read_parquet(
#     get_route() / "evidences/processed_markov/test_markov_score_n4.parquet"
# )
# print(df.columns)
# print(df.head())


mk = pd.read_parquet(
    get_route() / "evidences/processed_markov/test_markov_score_n4.parquet"
)

diff = np.abs(mk["markov_logprob"] - mk["avg_logprob_char"] * mk["T"])
print("max|diff|:", diff.max())
print(">1e-6 errores:", (diff > 1e-6).mean())
print(
    "perplexity ok?:",
    np.allclose(np.exp(-mk["avg_logprob_char"]), mk["perplexity"], rtol=1e-6),
)


print("validación de markov")
te = pd.read_parquet(get_route() / "evidences/markov_data/test.parquet")[
    ["password_id", "password_leet"]
]
mk2 = mk.merge(te, on="password_id", how="left")
len_leet = mk2["password_leet"].astype(str).str.len()

print("T == len(password_leet):", (mk2["T"].to_numpy() == len_leet.to_numpy()).mean())
print(
    "length == len(password_leet):",
    (mk2["length"].to_numpy() == len_leet.to_numpy()).mean(),
)
