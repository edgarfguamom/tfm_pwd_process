# scripts/join_split.py
import pandas as pd, os
from utils import get_route

TRAIN = get_route() / "evidences/markov_data/train.parquet"
TEST = get_route() / "evidences/markov_data/test.parquet"
OUT = get_route() / "evidences/markov_data/preprocessed_with_split.parquet"

tr = pd.read_parquet(TRAIN)
tr["split"] = "train"
te = pd.read_parquet(TEST)
te["split"] = "test"

needed = ["password_leet", "password_id", "pass_type", "split"]
for df in (tr, te):
    for col in ["password_id"]:
        if col not in df.columns:
            raise SystemExit(
                f"Falta columna requerida '{col}' en {TRAIN if df is tr else TEST}"
            )

df = pd.concat([tr, te], ignore_index=True)
os.makedirs("evidences/markov_data", exist_ok=True)
df.to_parquet(OUT, index=False)
print(f"OK -> {OUT}, filas={len(df)}")
