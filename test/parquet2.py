import re
import pandas as pd
from utils import get_route

df = pd.read_parquet(
    get_route()
    / "evidences"
    / "1_5_train_test_data"
    / "preprocessed_with_split.parquet"
)

df = df.rename(
    columns={
        "suffix_d_len": "digit_suffix_len",
        "suffix_is_year": "has_year",
        "orig_tpl": "template",
    }
)

# (Opcional) año en cualquier parte, no sólo sufijo:
if "password_leet" in df.columns:
    year_any = (
        df["password_leet"]
        .astype(str)
        .str.contains(r"(19[5-9]\d|20[0-4]\d)", regex=True)
    )
    # si quieres conservar ambos, crea has_year_any; si quieres reemplazar, comenta la línea de abajo:
    df["has_year_any"] = year_any
    # df["has_year"] = df["has_year"] | year_any  # <- usa esto si quieres ampliar la definición

df.to_parquet(
    get_route() / "evidences" / "1_5_train_test_data" / "passwords_enriched.parquet",
    index=False,
)
print("OK -> evidences/preprocessed/passwords_enriched.parquet")
