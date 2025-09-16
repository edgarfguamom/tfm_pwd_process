import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import get_route

# documents
PCFG_TEST = get_route() / "evidences/processed_pcfg/pcfg_probs_test.parquet"
MARKOV_SCORES = get_route() / "evidences/processed_markov/test_markov_score_n4.parquet"
TEST_PARQUET = get_route() / "evidences/markov_data/test.parquet"
OUT_BOTH_CSV = get_route() / "evidences/pcfg_markov/coverage_markov_vs_pcfg.csv"
OUT_IMG = get_route() / "evidences/pcfg_markov/coverage_markov_vs_pcfg.png"
OUT_SUMMARY = get_route() / "evidences/pcfg_markov/fair_summary.csv"

MARKOV_LOGPROB_COL = "markov_logprob"
MARKOV_AVG_CHAR_COL = "avg_logprob_char"
PWD_COL = "password_leet"
ID_COL = "password_id"

MAX_N = 1_000_000
GRID_POINTS = 30


def safe_exp(x):
    x = np.asarray(x, dtype=float)
    x = np.clip(x, -745.0, 100.0)
    return np.exp(x)


def proxy_coverage(probs: np.ndarray, Ns: np.ndarray) -> pd.DataFrame:
    probs = probs.reshape(-1, 1)
    out = []
    for N in Ns:
        log1m_p = np.log1p(-probs)
        term = np.exp(N * log1m_p)
        cov = (1.0 - term).mean()
        out.append({"N": int(N), "coverage": float(cov)})
    return pd.DataFrame(out)


def main():
    os.makedirs("reports", exist_ok=True)

    te = pd.read_parquet(TEST_PARQUET)[[ID_COL, PWD_COL]]
    pcfg = pd.read_parquet(PCFG_TEST)[[ID_COL, "pcfg_logprob"]]
    mk = pd.read_parquet(MARKOV_SCORES)

    if MARKOV_LOGPROB_COL in mk.columns:
        mk2 = mk[[ID_COL, MARKOV_LOGPROB_COL]].rename(
            columns={MARKOV_LOGPROB_COL: "markov_logprob"}
        )
    elif MARKOV_AVG_CHAR_COL in mk.columns:
        mk2 = mk[[ID_COL, MARKOV_AVG_CHAR_COL]].merge(
            te[[ID_COL, PWD_COL]], on=ID_COL, how="left"
        )
        mk2["markov_logprob"] = (
            mk2[MARKOV_AVG_CHAR_COL] * mk2[PWD_COL].astype(str).str.len()
        )
        mk2 = mk2[[ID_COL, "markov_logprob"]]
    else:
        raise SystemExit(
            "No encuentro ni 'markov_logprob' ni 'avg_logprob_char' en los scores de Markov"
        )

    # Merge 1:1 por ID sobre el TEST original para no perder filas “silenciosamente”
    df = te.merge(pcfg, on=ID_COL, how="left").merge(mk2, on=ID_COL, how="left")

    # Comprobaciones de justicia
    total_test = len(te)
    merged_rows = len(df)
    missing_pcfg = df["pcfg_logprob"].isna().sum()
    missing_mkv = df["markov_logprob"].isna().sum()

    # p=0 para PCFG en NaN o -inf (equivalen a no visto / imposible)
    pcfg_lp = df["pcfg_logprob"].to_numpy()
    pcfg_lp = np.where(np.isfinite(pcfg_lp), pcfg_lp, -np.inf)
    p_pcfg = safe_exp(pcfg_lp)

    # para Markov, quitamos solo filas sin score (NaN); eso hace justo el cruce
    valid = np.isfinite(df["markov_logprob"].to_numpy())
    kept = valid.sum()
    if kept < total_test:
        print(
            f"[AVISO] Markov no tiene score para {total_test - kept} filas; la comparación se hará sobre {kept} comunes."
        )

    # Filtra a comunes (Markov válido); PCFG puede tener p=0 y se conserva
    df = df[valid].copy()
    p_pcfg = p_pcfg[valid]
    p_mkv = safe_exp(df["markov_logprob"].to_numpy())

    # Métricas: cobertura proxy
    Ns = np.unique(np.geomspace(1, MAX_N, GRID_POINTS).astype(int))
    cov_pcfg = proxy_coverage(p_pcfg, Ns)
    cov_pcfg["model"] = "PCFG"
    cov_mkv = proxy_coverage(p_mkv, Ns)
    cov_mkv["model"] = "Markov"
    both = pd.concat([cov_pcfg, cov_mkv], ignore_index=True)
    both.to_csv(OUT_BOTH_CSV, index=False)

    # Métricas: NLL (cap a valor alto para -inf)
    BIG = 1e6
    nll_pcfg = np.where(p_pcfg > 0, -np.log(p_pcfg), BIG)
    nll_mkv = np.where(p_mkv > 0, -np.log(p_mkv), BIG)
    # CE por carácter
    lens = df[PWD_COL].astype(str).str.len().to_numpy().clip(1, None)
    cechar_pcfg = nll_pcfg / lens
    cechar_mkv = nll_mkv / lens

    # OOV de PCFG (p=0)
    oov_rate = float((p_pcfg == 0).mean())

    # Resumen a CSV
    summary = pd.DataFrame(
        [
            {
                "rows_test_original": int(total_test),
                "rows_merged_for_eval": int(len(df)),
                "missing_pcfg_scores": int(missing_pcfg),
                "missing_markov_scores": int(missing_mkv),
                "mean_NLL_PCFG": float(np.mean(nll_pcfg)),
                "mean_NLL_Markov": float(np.mean(nll_mkv)),
                "mean_CEchar_PCFG": float(np.mean(cechar_pcfg)),
                "mean_CEchar_Markov": float(np.mean(cechar_mkv)),
                "pcfg_OOV_rate": oov_rate,
            }
        ]
    )
    summary.to_csv(OUT_SUMMARY, index=False)

    # Plot cobertura
    plt.figure()
    for name, sub in both.groupby("model"):
        plt.plot(sub["N"], sub["coverage"], marker="o", linewidth=1, label=name)
    plt.xscale("log")
    plt.xlabel("N (intentos)")
    plt.ylabel("Cobertura esperada (proxy)")
    plt.title("Cobertura proxy vs N — Markov vs PCFG (split congelado)")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend()
    plt.savefig(OUT_IMG, bbox_inches="tight", dpi=150)
    print("Listo:")
    print(f"- {OUT_BOTH_CSV}")
    print(f"- {OUT_IMG}")
    print(f"- {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
