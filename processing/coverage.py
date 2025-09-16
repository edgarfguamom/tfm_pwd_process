from __future__ import annotations
from typing import Iterable
import os
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from processing.configs.config import MarkovConfig
from processing.utils import read_parquet_frame


def _test_ngrams_for_corpus(cfg: MarkovConfig, texts: Iterable[str]):
    """
    Analiza el corpus de un texto y cálcula sus n-grams y
    n-grams únicos
        Params:
            - cfg (MarkovConfig): Objeto con la configuración a aplicar
            - text (list[str]): Lista de texto a analizar
        Return:
            - c (Counter): Diccionario con la frecuencia de N-grams
            - total (int): Número de n-grams encontrados
            - len (vocab_seen) (int): Cántidad de n-grams únicos
    """

    def ngrams_of(text):
        seq = [cfg.start_token] * (cfg.n - 1) + list(text) + [cfg.end_token]
        for i in range(len(seq) - cfg.n + 1):
            ng = tuple(seq[i : i + cfg.n])
            yield (tuple(ng[:-1]), ng[-1])

    c = Counter()
    total = 0
    vocab_seen = set()
    for t in texts:
        s = "" if t is None else str(t)
        for ctx, tok in ngrams_of(s):
            c[(ctx, tok)] += 1
            total += 1
            vocab_seen.add((ctx, tok))
    return c, total, len(vocab_seen)


def coverage_curve(
    train_path: str, test_path: str, cfg: MarkovConfig, out_csv: str, out_png: str
):
    """
    Cálculo de la curva de cobertura de los dataset frente a N caracteres
        Params:
            - train_path (str): Ruta del dataframe de entrenamiento
            - test_path (str): Ruta del dataframe de prueba
            - cfg (MarkovConfig): Objeto con las configuraciones a aplicar
            - out_csv (str): Ruta para el dataframe de resultado
            - out_png (str): Ruta para la gráfica de la curva de de cobertura
        Return:
            - None
    """

    df_train = read_parquet_frame(train_path, cols=[cfg.field])
    df_test = read_parquet_frame(test_path, cols=[cfg.field])

    test_counts, test_tokens, test_unique = _test_ngrams_for_corpus(
        cfg, df_test[cfg.field].astype(str).tolist()
    )
    total_chars_train = int(df_train[cfg.field].astype(str).str.len().sum())
    thresholds = [10**k for k in range(4, 9) if 10**k <= total_chars_train] or [
        min(10_000, total_chars_train)
    ]

    seen = set()
    coverage_rows = []
    acc_chars = 0
    th_i = 0
    current_threshold = thresholds[th_i]

    def add_text_to_seen(text: str):
        nonlocal acc_chars
        s = "" if text is None else str(text)
        acc_chars += len(s)
        seq = [cfg.start_token] * (cfg.n - 1) + list(s) + [cfg.end_token]
        for i in range(len(seq) - cfg.n + 1):
            ng = (tuple(seq[i : i + cfg.n - 1]), seq[i + cfg.n - 1])
            seen.add(ng)

    for t in df_train[cfg.field].astype(str).tolist():
        add_text_to_seen(t)
        while acc_chars >= current_threshold:
            covered_tokens = sum(cnt for ng, cnt in test_counts.items() if ng in seen)
            covered_unique = sum(1 for ng in test_counts.keys() if ng in seen)
            coverage_rows.append(
                {
                    "N_chars": current_threshold,
                    "coverage_token": covered_tokens / max(test_tokens, 1),
                    "coverage_unique": covered_unique / max(test_unique, 1),
                }
            )
            th_i += 1
            if th_i >= len(thresholds):
                break
            current_threshold = thresholds[th_i]
        if th_i >= len(thresholds):
            break

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    pd.DataFrame(coverage_rows).to_csv(out_csv, index=False)

    fig = plt.figure()
    xs = [r["N_chars"] for r in coverage_rows]
    yt = [r["coverage_token"] for r in coverage_rows]
    yu = [r["coverage_unique"] for r in coverage_rows]
    plt.plot(xs, yt, marker="o", label="Cobertura (tokens)")
    plt.plot(xs, yu, marker="s", label="Cobertura (únicos)")
    plt.xscale("log")
    plt.xlabel("Tamaño entrenamiento (caracteres, log10)")
    plt.ylabel("Cobertura")
    plt.title(f"Cobertura Markov n={cfg.n}, α={cfg.alpha}")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", dpi=160)
    plt.close(fig)
