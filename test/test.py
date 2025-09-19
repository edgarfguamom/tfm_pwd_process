import pandas as pd
from utils import get_route


markov = pd.read_parquet(
    get_route() / "evidences" / "2_processing_markov" / "test_markov_score_n4.parquet"
)

# print("markov")
# print("================")
# print(markov.head())
# print(markov.columns)
# print(len(markov))


base = pd.read_parquet(
    get_route()
    / "evidences"
    / "1_5_train_test_data"
    / "preprocessed_with_split.parquet"
)

print("base")
print("================")
print(base.head())
print(base.columns)
print(len(base))


print("==========================")
markov = markov.rename(columns={"markov_logprob": "score_markov"})
merge_keys = ["password_id"]

if "dataset_id" in base.columns and "dataset_id" in markov.columns:
    merge_keys.append("dataset_id")

if markov.duplicated(subset=merge_keys).any():
    mark = markov.sort_values("score_markov", ascending=False).drop_duplicates(
        subset=merge_keys, keep="first"
    )

df = base.merge(markov[merge_keys + ["score_markov"]], on=merge_keys, how="left")

# split ya viene del Día 1, no lo toques
print(df["split"].value_counts(dropna=False))
df.to_parquet(
    "evidences/1_5_train_test_data/passwords_test_with_markov.parquet", index=False
)

print(markov.columns)


# df = pd.read_parquet(
#     get_route() / "evidences" / "3_processed_pcfg" / "pcfg_topk.parquet"
# )
#
# print(df.head())
# print(df.columns)
# print(len(df))
#
#
# df = pd.read_parquet(
#     get_route() / "evidences" / "3_processed_pcfg" / "pcfg_probs_test.parquet"
# )
#
# print(df.head())
# print(df.columns)
# print(len(df))


# df = pd.read_parquet(
#     get_route() / "evidences" / "4_policy" / "reports" / "risk_bands.parquet"
# )
#
# print(df.head())
# print(df.columns)
#
#
# df = pd.read_parquet(
#     get_route() / "evidences" / "4_policy" / "reports" / "sensitivity_policies.parquet"
# )
# df = pd.read_parquet(
#     get_route() / "evidences" / "2_pr" / "reports" / "sensitivity_policies.parquet"
# )
# print("markov")
# print("================")
# print(df.head())
# print(df.columns)
