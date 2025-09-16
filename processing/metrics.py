from __future__ import annotations
import math
import time
import pandas as pd
from typing import Dict, Any, Optional
from processing.configs.config import MarkovConfig
from processing.utils import dataset_fingerprint, config_hash


def compute_global_metrics(
    scores_df: pd.DataFrame,
    cfg: MarkovConfig,
    train_path: Optional[str] = None,
    test_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Genera métricas globales de markov
        Params:
            - scores_df (DataFrame): Dataframe a analizar
            - cfg (MarkovConfig): Objeto con las metricas a Aplicar
            - test_path (str): Ruta del dataset de prueba
            - train_path (str): Ruta del dataset a analizar

        Return:
            - metrics (Dict[str,Any]): Diccionario con las métricas calculadas
    """
    total_lp = float(scores_df["markov_logprob"].sum())
    total_T = int(scores_df["T"].sum())
    avg_lp = total_lp / max(total_T, 1)
    perplexity = math.exp(-avg_lp) if cfg.log_base == "e" else 2 ** (-avg_lp)
    metrics = {
        "n": cfg.n,
        "alpha": cfg.alpha,
        "log_base": cfg.log_base,
        "avg_logprob_char": avg_lp,
        "perplexity": perplexity,
        "total_chars_scored": total_T,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config_hash": config_hash(cfg),
    }
    if train_path:
        metrics["train_fingerprint"] = dataset_fingerprint(train_path, cfg.field)
    if test_path:
        metrics["test_fingerprint"] = dataset_fingerprint(test_path, cfg.field)
    return metrics

