from __future__ import annotations
import numpy as np
import pandas as pd
import glob
from pathlib import Path
from utils import get_route
from typing import Dict, Any, Optional, List
import os
import json
import hashlib
from processing.configs.config import MarkovConfig


def read_any(path: str, field: str) -> pd.DataFrame:
    """
    Lee ficheros segun una ruta designada
        Params
            - path (str): ruta del documento
            - fierd (str): columnas a examinar
        Return
            - df (DataFrame): Dataframe del documento
    """
    p = get_route() / Path(path)
    if p.is_dir():
        files = sorted(glob.glob(str(p / "*.parquet")))
        if not files:
            raise SystemExit(f"No se encontraron .parquet en {path}")
        dfs = [pd.read_parquet(f) for f in files]
        print(dfs[0].columns)
        df = pd.concat(dfs, ignore_index=True)
    else:
        df = pd.read_parquet(path)
    if field not in df.columns:
        raise SystemExit(f"Falta el campo '{field}' en {path}")
    return df


def stratified_split_by_length(
    df: pd.DataFrame, test_size: float, seed: int, nbins: int = 10
):
    """
    División estratificada de un dataframe en dos subconjuntos train y test
        Params:
            - df (DataFrame): Dataframe a tratar
            - test_size (float): tamaño del test
            - seed (int): semilla para la generación de números aleatorios
            - nbins (int): Número de estratos para agrupar las longitudes
        Return:
            - train (DataFrame): Dataframe de entrenamiento
            - test (DataFrame): DataFrame de prueba
    """
    lengths = df["length"].astype(int)
    uniq = lengths.nunique()
    bins = min(nbins, max(2, uniq))
    try:
        strata = pd.qcut(lengths, q=bins, duplicates="drop")
    except Exception:
        strata = pd.cut(lengths, bins=bins, include_lowest=True)
    df = df.copy()
    df["_strata"] = strata.astype(str)

    rng = np.random.default_rng(seed)
    test_idx = []
    for s, grp in df.groupby("_strata", group_keys=False):
        n = len(grp)
        k = max(1, int(round(n * test_size)))
        idx = grp.sample(n=k, random_state=seed).index
        test_idx.append(idx)
    test_idx = (
        pd.Index(np.concatenate([i.values for i in test_idx]))
        if test_idx
        else pd.Index([])
    )
    test = df.loc[test_idx].drop(columns=["_strata"])
    train = df.drop(index=test_idx).drop(columns=["_strata"])
    return train, test


def read_parquet_frame(path: str, cols: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Lee un parquet con unas columnas definidas
        Params:
            - path (str): Ruta del arhivo parquet
            - cols (Optional[List[str]]): Columnas del parquet, por defecto en None
        Return:
            - DataFrame: Dataframe con la información de parquet
    """
    p = str(get_route() / path)
    return pd.read_parquet(p, columns=cols) if cols else pd.read_parquet(p)


def save_parquet(df: pd.DataFrame, path: str):
    """
    Almacena un dataframe en un partque en una ruta designada
        Params:
            - df (DataFrame): DataFrame a almacenar
            - path (str): Ruta del fichero
    """
    p = get_route() / path

    os.makedirs(os.path.dirname(p), exist_ok=True)
    df.to_parquet(p, index=False)


def save_json(obj: Dict[str, Any], path: str):
    """
    Almacena un diccionario en un json en una ruta designada
        Params:
            - obj (Dict[str, Any]]): Diccionario a almacenar
            - path (str): Ruta del fichero
    """
    p = get_route() / path
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_config(path: str) -> MarkovConfig:
    """
    Carga la configuración a realizar
        Params:
            - path (str): Ruta del archivo con la configuración
        Return:
            - MarkovConfig: Objeto con la configuración a realizar
    """
    return MarkovConfig.load(path)


def config_hash(cfg: MarkovConfig) -> str:
    """
    Genera un hash256 a partir de la configuración usada
        Params:
            - cfg (MarkovConfig): Objeto con la configuración a realizar
        Return:
            - hash256: Hash de la configuración
    """
    s = json.dumps(cfg.to_dict(), sort_keys=True)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def dataset_fingerprint(parquet_path: str, field: str, sample_rows: int = 1000) -> str:
    """
    Genera una huella digital estable y no reversible de un
    conjunto de datos
        Params:
            - parquet_path (str): ruta del archivo base
            - field (str):  columna de referencia
            - sample_rows: Número de filas a leer
        Return:
            - acc (SHA256): Hash del conjunto de datos
    """
    p = get_route() / parquet_path
    try:
        df = pd.read_parquet(p, columns=[field])
    except Exception:
        meta = f"{parquet_path}|size={p.stat().st_size if p.exists() else -1}"
        return hashlib.sha256(meta.encode("utf-8")).hexdigest()
    series = df[field].astype(str).head(sample_rows)
    acc = hashlib.sha256()
    for s in series:
        acc.update(
            f"len={len(s)};h={hashlib.sha256(s.encode('utf-8')).hexdigest()}".encode(
                "utf-8"
            )
        )
    acc.update(f"rows={len(df)}".encode("utf-8"))
    return acc.hexdigest()
