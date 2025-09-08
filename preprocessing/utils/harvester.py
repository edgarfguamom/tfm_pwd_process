from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import json
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import utils


def write_partitioned_parquet(
    df: pd.DataFrame,
    dataset_id: str,
    stage: str,
    partition_cols: list[str] | None = None,
    schema_version: str = "v1",
) -> Path:
    """
    Escribe un DataFrame como dataset Parquet particionado.
        Params:
            - df (DataFrame): dataframe a guardar
            - dataset_id (str): id del dataframe
            - stage (str): etapa del procesamiento que se ha alcanzado
            - partition_cols (list[str] | None): Lista de columnas a
              usar para particionar el dataset (por defecto dataset_id)
            - schema_version (str): versión del archivo generado
        Return:
            - (Path): Ruta donde se genero el parquet
    """

    if partition_cols is None:
        partition_cols = ["dataset_id"]

    out_dir = utils.get_route() / "evidences" / f"{stage}-{schema_version}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    if "dataset_id" not in df.columns:
        df["dataset_id"] = dataset_id
    if "schema_version" not in df.columns:
        df["schema_version"] = schema_version

    df = df.convert_dtypes()
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_to_dataset(
        table,
        root_path=str(out_dir),
        # partition_cols=[c for c in partition_cols if c in df.columns],
        partition_cols=None,
        use_dictionary=True,
    )
    return out_dir


def write_manifest(
    base_dir: str | Path,
    dataset_id: str,
    stage: str,
    schema_version: str,
    code_rev: str,
    params: dict,
    sources: list[dict],
) -> Path:
    """
    Crea/actualiza un manifest JSON a manera de registro del proceso realizado
        Params:
            - (str | None): directorio donde se va generar el archivo
            - dataset_id (str): id del dataset
            - stage (str): etapa del procesamiento que se ha alcanzado
            - schema_version (str): versión del archivo generado
            - code_rev (str): Versión del análisis
            - params (dict): parametros usados en el procesamiento/análisis del archivo
            - sources: Ruta del/los archivo/s analizados
        Return:
            - (Path): Ruta del arhivo JSON generado

    """
    manifest_dir = utils.get_route() / "evidences" / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"{dataset_id}_{stage}_{schema_version}.json"

    payload = {
        "dataset_id": dataset_id,
        "stage": stage,
        "schema_version": schema_version,
        "code_rev": code_rev,
        "params": params,
        "sources": sources,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return manifest_path
