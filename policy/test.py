import pandas as pd

swdf = pd.read_parquet("evidences/4_1_policy/reports/sensitivity_for_recommend.parquet")
print("use_template=True filas:", (swdf["use_template"] == True).sum())
print(
    "affected_template (p50) cuando use_template=True:",
    swdf.loc[swdf["use_template"] == True, "affected_template"].median(),
)
