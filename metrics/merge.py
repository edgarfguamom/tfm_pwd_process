import pandas as pd


def merge_scores(
    df_base: pd.DataFrame,
    markov_path: str = None,
    markov_score_col: str = "markov_logprob",
    pcfg_path: str = None,
    pcfg_score_col: str = "pcfg_logprob",
) -> pd.DataFrame:
    df = df_base.copy()
    merge_keys = ["password_id"]
    if "dataset_id" in df.columns:
        merge_keys.append("dataset_id")

    if markov_path:
        mk = pd.read_parquet(markov_path)
        if markov_score_col not in mk.columns:
            raise ValueError(
                f"No se encontró la columna '{markov_score_col}' en {markov_path}"
            )
        mk = mk.rename(columns={markov_score_col: "score_markov"})
        if mk.duplicated(subset=[k for k in merge_keys if k in mk.columns]).any():
            mk = mk.sort_values("score_markov", ascending=False).drop_duplicates(
                subset=[k for k in merge_keys if k in mk.columns], keep="first"
            )
        df = df.merge(
            mk[[c for c in merge_keys if c in mk.columns] + ["score_markov"]],
            on=[c for c in merge_keys if c in mk.columns],
            how="left",
        )

    if pcfg_path:
        pc = pd.read_parquet(pcfg_path)
        if pcfg_score_col not in pc.columns:
            raise ValueError(
                f"No se encontró la columna '{pcfg_score_col}' en {pcfg_path}"
            )
        pc = pc.rename(columns={pcfg_score_col: "pcfg_logprob"})
        if pc.duplicated(subset=[k for k in merge_keys if k in pc.columns]).any():
            pc = pc.sort_values("pcfg_logprob", ascending=False).drop_duplicates(
                subset=[k for k in merge_keys if k in pc.columns], keep="first"
            )
        df = df.merge(
            pc[[c for c in merge_keys if c in pc.columns] + ["pcfg_logprob"]],
            on=[c for c in merge_keys if c in pc.columns],
            how="left",
        )

    return df
