from __future__ import annotations
from typing import Optional, List
import pandas as pd


def load_inputs(path_main: str, path_markov: Optional[str]) -> pd.DataFrame:
    """
    Espera que el dataset principal tenga al menos:
    - password_id, dataset_id, password_leet (o password_norm), length (si existe)
    Y que el markov (opcional) tenga: password_id, perplexity (u otros scores)
    """
    df = pd.read_parquet(path_main)

    if "password_leet" not in df.columns and "password_norm" in df.columns:
        df = df.rename(columns={"password_norm": "password_leet"})

    if "length" not in df.columns and "password_leet" in df.columns:
        df["length"] = df["password_leet"].astype(str).str.len()

    if path_markov:
        mk = pd.read_parquet(path_markov)
        keep: List[str] = [
            c
            for c in ["password_id", "perplexity", "avg_logprob_char", "markov_logprob"]
            if c in mk.columns
        ]
        mk = mk[keep].drop_duplicates("password_id")
        df = df.merge(mk, on="password_id", how="left")

    for col in ["dataset_id", "password_id"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    return df
