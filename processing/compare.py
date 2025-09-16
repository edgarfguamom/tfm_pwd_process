from __future__ import annotations
import re, json, glob
from pathlib import Path
from typing import Dict, List
import pandas as pd
import matplotlib.pyplot as plt
from utils import get_route

REPORTS = get_route() / "evidences/reports_markov"


def load_metrics() -> pd.DataFrame:
    rows = []
    for p in REPORTS.glob("markov_metrics_n*.json"):
        m = json.loads(p.read_text(encoding="utf-8"))
        n = int(re.search(r"_n(\d+)\.json$", p.name).group(1))
        rows.append(
            {
                "n": n,
                "perplexity": float(m["perplexity"]),
                "avg_logprob_char": float(m["avg_logprob_char"]),
                "total_chars_scored": int(m["total_chars_scored"]),
                "metrics_file": str(p),
            }
        )
    if not rows:
        raise SystemExit(
            "No encontré reports/markov_metrics_n*.json. Corre primero run_markov_grid.py."
        )
    return pd.DataFrame(rows).sort_values("n")


def last_coverage_for_n(n: int):
    p = REPORTS / f"coverage_markov_n{n}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if df.empty:
        return None
    row = df.sort_values("N_chars").iloc[-1]
    return {
        "N_max": int(row["N_chars"]),
        "cov_tokens": float(row["coverage_token"]),
        "cov_unique": float(row["coverage_unique"]),
    }


def choose_winner(df: pd.DataFrame) -> int:
    best_pp = df["perplexity"].min()
    cands = df[df["perplexity"] <= best_pp + 1e-12]["n"].tolist()
    if len(cands) == 1:
        return cands[0]
    # desempate por cobertura tokens
    best = cands[0]
    best_cov = -1.0
    for n in cands:
        cov = last_coverage_for_n(n)
        score = -1.0 if not cov else cov["cov_tokens"]
        if score > best_cov:
            best_cov, best = score, n
    return best


def plot_perplexity(df: pd.DataFrame):
    plt.figure()
    plt.plot(df["n"], df["perplexity"], marker="o")
    plt.xlabel("n")
    plt.ylabel("Perplejidad (menor es mejor)")
    plt.title("Perplejidad vs n (α=0.5)")
    plt.grid(True, linestyle="--", alpha=0.4)
    (REPORTS / "markov_grid_perplexity.png").parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(REPORTS / "markov_grid_perplexity.png", dpi=160, bbox_inches="tight")
    plt.close()


def plot_coverage_overlay(ns: List[int]):
    plt.figure()
    legend = []
    for n in sorted(ns):
        p = REPORTS / f"coverage_markov_n{n}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        plt.plot(df["N_chars"], df["coverage_token"], marker="o", label=f"Tokens n={n}")
        plt.plot(
            df["N_chars"], df["coverage_unique"], marker="s", label=f"Únicos n={n}"
        )
        legend.extend([f"Tokens n={n}", f"Únicos n={n}"])
    if not legend:
        return
    plt.xscale("log")
    plt.xlabel("Tamaño entrenamiento (caracteres, log10)")
    plt.ylabel("Cobertura")
    plt.title("Cobertura Markov: overlay por n")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend()
    plt.savefig(
        REPORTS / "markov_grid_coverage_overlay.png", dpi=160, bbox_inches="tight"
    )
    plt.close()


def write_texts(df: pd.DataFrame, winner: int):
    REPORTS.mkdir(parents=True, exist_ok=True)
    df.sort_values(["perplexity", "n"]).to_csv(
        REPORTS / "markov_grid_summary.csv", index=False
    )

    # textos
    wrow = df[df["n"] == winner].iloc[0]
    losers = df[df["n"] != winner].sort_values("n")["n"].tolist()
    covW = last_coverage_for_n(winner)

    md = []
    md.append("**Búsqueda del orden n en Markov (α=0.5).** ")
    md.append(
        f"Se evaluaron n∈{{{', '.join(map(str, df['n'].tolist()))}}} en el mismo split de test "
        f"(caracteres puntuados: {int(wrow['total_chars_scored']):,}). "
    )
    md.append(
        f"El mejor modelo fue n={winner} con **perplejidad {wrow['perplexity']:.3f}** "
        f"(avg_logprob_char={wrow['avg_logprob_char']:.6f}). "
    )
    if covW:
        md.append(
            f"A nivel de cobertura al mayor N medido, n={winner} obtuvo "
            f"{covW['cov_tokens'] * 100:.1f}% (tokens) y {covW['cov_unique'] * 100:.1f}% (únicos). "
        )
    md.append(
        "La tendencia muestra rendimientos decrecientes al aumentar n por *sparsity*; "
        "se adopta n={winner} como baseline reproducible."
    )
    md_text = "".join(md).replace("{winner}", str(winner))
    (REPORTS / "markov_grid_summary.md").write_text(md_text, encoding="utf-8")

    tex = (
        "\\textbf{Búsqueda del orden $n$ en Markov ($\\alpha=0.5$).} "
        f"Se evaluaron $n\\in\\{{{', '.join(map(str, df['n'].tolist()))}}}$ en el mismo test "
        f"(caracteres puntuados: {int(wrow['total_chars_scored']):,}). "
        f"El mejor modelo fue $n={winner}$ con perplejidad $\\mathrm{{PP}}={wrow['perplexity']:.3f}$ "
        f"y media $\\overline{{\\log p}}={wrow['avg_logprob_char']:.6f}$. "
        + (
            f"En cobertura al mayor $N$, $n={winner}$ logró "
            f"{covW['cov_tokens'] * 100:.1f}\\% (tokens) y {covW['cov_unique'] * 100:.1f}\\% (únicos). "
            if covW
            else ""
        )
        + "Se observa el compromiso cobertura--sparsity al aumentar $n$. "
        f"Adoptamos $n={winner}$ como baseline."
    )
    (REPORTS / "markov_grid_summary.tex").write_text(tex, encoding="utf-8")


def main():
    df = load_metrics()
    winner = choose_winner(df)
    plot_perplexity(df)
    plot_coverage_overlay(df["n"].tolist())
    write_texts(df, winner)
    print("✓ Generado:")
    print("  - reports/markov_grid_summary.csv")
    print("  - reports/markov_grid_perplexity.png")
    print("  - reports/markov_grid_coverage_overlay.png (si había coverage)")
    print("  - reports/markov_grid_summary.md")
    print("  - reports/markov_grid_summary.tex")
    print(f"  → Ganador por criterio (PP y cobertura): n={winner}")


if __name__ == "__main__":
    main()
