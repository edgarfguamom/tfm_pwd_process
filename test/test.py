import pandas as pd
from utils import get_route
import numpy as np
import math
from collections import Counter
import os
import json


# markov = pd.read_parquet(
#     get_route() / "evidences" / "2_processing_markov" / "test_markov_score_n4.parquet"
# )
#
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
test = pd.read_parquet(
    get_route() / "evidences" / "1_5_train_test_data" / "test.parquet"
)

#
print("base")
print("================")
print(base.head())
print(base.columns)
print(len(base))
print(base.head(1).to_dict())
# data = base.head(1).to_dict()
#
# df = test.copy()


# test = pd.read_parquet(
#     get_route() / "evidences" / "1_5_train_test_data" / "test.parquet"
# )
# print(test.head())
# print(len(test))
# print(test.columns)
# def to_tpl(s):
#     return "+".join(
#         "L" if c.isalpha() else "D" if c.isdigit() else "S" for c in s or ""
#     )
#
#
# df["leet_tpl"] = df["password_leet"].astype(str).map(to_tpl)
#
# res = df[
#     ["password_leet", "leet_tpl", "domain", "suffix_is_year", "suffix_d_len"]
# ].copy()
# # Join con Markov n=4/5/6 por password_leet
# for n in (4, 5, 6):
#     m = pd.read_parquet(f"evidences/markov_rview/test_markov_score_n{n}.parquet")[
#         ["password_leet", "avg_logprob_char", "perplexity"]
#     ]
#     res = res.merge(
#         m.add_suffix(f"_n{n}"),
#         left_on="password_leet",
#         right_on=f"password_leet_n{n}",
#         how="left",
#     ).drop(columns=[f"password_leet_n{n}"])
# Join con PCFG por password (si tus scores usan 'password' exacto); si no, normaliza claves antes.
print("pcfg_topk.parquet")
pcfg = pd.read_parquet("evidences/3_processed_pcfg/pcfg_topk.parquet")[
    ["password", "logprob"]
]
print(len(pcfg))
# si 'password' == 'password_leet', renombra:
# pcfg = pcfg.rename(columns={"password": "password_leet", "logprob": "pcfg_logprob"})
# res = res.merge(pcfg, on="password_leet", how="left")
# res.to_parquet("4_policy/dataset_results_join.parquet", index=False)


# tpl_test = (
#     test["password_leet"]
#     .astype(str)
#     .map(
#         lambda s: "+".join(
#             "L" if c.isalpha() else "D" if c.isdigit() else "S" for c in s
#         )
#     )
# )
# vc = (tpl_test.value_counts(normalize=True) * 100).head(10)
# print("Top10 reales (%):\n", vc)
#
# c = Counter(test)
# ps = np.array([v / sum(c.values()) for v in c.values()], float)
# H = -np.sum(ps * np.log(ps))
# K = len(c)
# Hn = H / math.log(K)
# print("Hnorm_tpl(real)=", round(Hn, 3), "K(real)=", K)
#
# from collections import Counter
# import numpy as np, math
#
# c = Counter(tpl_test)  # tpl_test = serie de plantillas del test real
# total = sum(c.values())
# ps = np.array([v / total for v in c.values()], float)
#
# H = -np.sum(ps * np.log(ps))  # nats
# Hmax = math.log(len(c))  # nats
# Hnorm = H / Hmax
#
# print("H =", H, "Hmax =", Hmax, "H/Hmax =", Hnorm)  # sin redondear
# print("Hnorm (6 decimales) =", f"{Hnorm:.6f}")
# print("desviación de uniforme (KL):", float(np.sum(ps * np.log(ps / (1 / len(c))))))


#
#
#
# print("==========================")
# markov = markov.rename(columns={"markov_logprob": "score_markov"})
# merge_keys = ["password_id"]
#
# if "dataset_id" in base.columns and "dataset_id" in markov.columns:
#     merge_keys.append("dataset_id")
#
# if markov.duplicated(subset=merge_keys).any():
#     mark = markov.sort_values("score_markov", ascending=False).drop_duplicates(
#         subset=merge_keys, keep="first"
#     )
#
# df = base.merge(markov[merge_keys + ["score_markov"]], on=merge_keys, how="left")
#
# print(df["split"].value_counts(dropna=False))
# df.to_parquet(
#     "evidences/1_5_train_test_data/passwords_test_with_markov.parquet", index=False
# )
#
#
df = pd.read_parquet(
    get_route() / "evidences" / "3_processed_pcfg" / "pcfg_topk.parquet"
)

print(df.head())
print(df.columns)
print(len(df))

print("========================")

print("pcfg_probs_test.parquet")
pc = pd.read_parquet(
    get_route() / "evidences" / "3_processed_pcfg" / "pcfg_probs_test.parquet"
)

print(pc.head())
print(pc.columns)
print(len(pc))
# print("1")
# print(pc["split"].value_counts(dropna=False))
# print("2")
# oov = (~np.isfinite(pc["pcfg_logprob"])).mean()
# print("PCFG OOV rate:", round(oov, 3))
# print("3")
# print(len(df), df["password"].nunique())
# print("monotónico desc:", (df["logprob"].diff().fillna(0) <= 0).all())
# print("4")
# S = set(test["password_leet"].astype(str))
# G = set(df["password"].astype(str))
# print("intersección (cobertura@∞ aprox):", round(len(S & G) / len(S), 4))
#
# print("5")
# mass = float(np.exp(df["logprob"]).sum())
# print("masa topK:", mass)
# print("6")
# pw = df["password"].astype(str).tolist()
# Ns = [10**i for i in range(1, 7)]
# for N in Ns:
#     hit = len(S & set(pw[:N])) / len(S)
#     print(f"N={N:,} cobertura_real={hit:.4f}")


# import numpy as np
# from scipy.special import logsumexp
#
# L = df["logprob"].to_numpy()
#
# # ¿Cuadra como log natural?
# mass_e = float(np.exp(L - logsumexp(L)).sum())
#
# # ¿Cuadra como log base 10?
# mass_10 = float((10 ** (L - np.log10(np.sum(10**L)))).sum())  # o usa L/np.log(10)
#
# print("Suma de probs si base e:", mass_e)  # ≈ 1.0 si es natural
# print("Suma de probs si base 10:", mass_10)  # ≈ 1.0 si fuera log10

#
#
# df = pd.read_parquet(
#     get_route() / "evidences" / "3_processed_pcfg" / "pcfg_probs_test.parquet"
# )
#
# print("probs_test")
# print("==============================================")
#
# print(df.head())
# print(df.columns)
# print(len(df))
#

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
#
#
#

# route = get_route() / "evidences" / "5_1_metrics" / "metrics.parquet"
# m = pd.read_parquet(route)
# print("Filas:", len(m), "Columnas:", len(m.columns))
# print("Columnas:", sorted(m.columns)[:12], "...")  # vista rápida
# print("n_all nulos %:", m["n_all"].isna().mean())
#
# # Dominio único y sin duplicados inesperados
# print("Dominios únicos:", m["domain"].nunique())
# dups = m["domain"].duplicated().sum()
# print("Duplicados de domain:", dups)
#
# # No NaN en métricas clave
# for col in [
#     "length_mean_all",
#     "length_median_all",
#     "length_p95_all",
#     "with_year_all",
#     "with_digit_suffix_all",
# ]:
#     if col in m.columns:
#         print(col, "nulos %:", m[col].isna().mean())
#
#
print("sensitive recommend")
m = pd.read_parquet("evidences/4_1_policy/reports/sensitivity_for_recommend.parquet")
print(m.head())
print(m.columns)
print(len(m.columns))

print("sensitive polices")
m = pd.read_parquet("evidences/4_1_policy/reports/sensitivity_policies.parquet")
print(m.head())
print(m.columns)
print(len(m.columns))

print("risk bands")
m = pd.read_parquet("evidences/4_1_policy/reports/risk_bands.parquet")
print(m.head())
print(m.columns)
print(len(m))
