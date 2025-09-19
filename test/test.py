import pandas as pd
from utils import get_route

df = pd.read_parquet(
    get_route() / "evidences" / "4_policy" / "reports" / "risk_bands.parquet"
)

print(df.head())
print(df.columns)


df = pd.read_parquet(
    get_route() / "evidences" / "4_policy" / "reports" / "sensitivity_policies.parquet"
)

print(df.head())
print(df.columns)
