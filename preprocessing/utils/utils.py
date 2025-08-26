import os
import re
import csv
import hmac
import hashlib
import pandas as pd
import unicodedata, pathlib
import datetime as dt
from elasticsearch.helpers import bulk
from pandas.api.types import infer_dtype

import utils as g_ut


def read_dataset(
    doc_name: str,
    separator: str = ",",
    chunksize: int | None = None,
    min_valid_ratio: float = 0.1,
) -> pd.DataFrame:
    """
    Leer registros de un archivo csv y crear un dataset
        Parameters:
            - doc_name (str): Nombre del documento
            - separator (str): Separador del csv
            - chunksize (int|None): Número de registros en caso de que el archivo maneje muchos registros
        Return:
            - df(Dataset): Dastaset con los datos del documento
    """

    document = g_ut.get_route() / f"metadata/{doc_name}"
    df = pd.read_csv(
        document,
        sep=separator,
        engine="python",
        chunksize=chunksize,
        on_bad_lines="skip",
    )
    if chunksize:
        return df

    df = df.dropna(axis=1, how="all")
    df = df.dropna(how="all")
    df = df.drop_duplicates()
    total_rows = len(df)

    if total_rows > 0 and df.shape[1] > 0:
        valid_ratio = df.notna().sum() / total_rows
        df = df.loc[:, valid_ratio >= min_valid_ratio]

        if df.shape[1] > 0:
            nunique = df.nunique(dropna=True)
            df = df.loc[:, nunique > 1]
    if "password" in df.columns:
        df = df.dropna(subset=["password"])

    return df


def read_textdata(doc_name: str, columns: list[str], separator: str) -> pd.DataFrame:
    """
    Lee un documentos tipo txt y genera un dataset a partir de este
        Parameters:
            - doc_name (str): Nombre del documento
            - columns (list[str]): Lista con los títulos del DataFrame
            - separator (str): Separador usado en el archivo
        Return:
            - df (DataFrame): Dataframe con los datos estructurados
    """
    data = []
    document = g_ut.get_route() / f"metadata/{doc_name}"
    with open(document, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            parts = line.split(separator, 1)
            if separator in line:
                parts = line.split(separator, 1)
                if len(parts) == 2:
                    email, password = parts
                    data.append((email.strip(), password.strip()))
                else:
                    data.append((parts[0].strip(), ""))

    print(columns)
    df = pd.DataFrame(data, columns=columns)
    df = df.dropna(axis=1, how="all")
    df = df.dropna(how="all")
    df = df.drop_duplicates()

    if "password" in df.columns:
        df = df.dropna(subset=["password"])

    return df


def infer_datatype(date_format=False, series: pd.Series = pd.Series()):
    """
    Detecta el tipo de cada columna. Para la columna
    tipo fecha es necesario entregar el formato
        Parameters:
            - serie(pd.Series): Columna del dataset
        Return:
            - tipo de dato inferido
    """
    dtype = infer_dtype(series, skipna=True)

    if date_format:
        return "date"

    if dtype in ("integer", "mixed-integer"):
        return "integer"
    elif dtype in ("floating", "mixed-integer-float"):
        return "float"
    elif dtype == "boolean":
        return "boolean"
    else:
        return "string"


def normalize_date(serie: pd.Series) -> pd.Series:
    """
    Infiere el formato de la fecha de una serie de pandas
        Parameters:
            - serie(pd.Series): Columna del dataset
        Return:
            - fecha en formato ISO8601
    """
    fechas = pd.to_datetime(serie, errors="coerce", utc=True)

    return fechas.dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_with_pepper(value: str) -> str:
    pepper = os.getenv("PEPPER", "")

    return hmac.new(
        key=pepper.encode("utf-8"), msg=value.encode("utf-8"), digestmod=hashlib.sha256
    ).hexdigest()


def encrypt_email(df: pd.DataFrame) -> pd.DataFrame:
    emails = df["email"].astype("string").str.strip().str.lower()

    parts = emails.str.partition("@")
    domain = parts[2].fillna("")
    mask = emails.notna() & (emails != "")
    email_encrypt = pd.Series("", index=df.index, dtype="string")
    email_encrypt[mask] = emails[mask].apply(lambda e: sha256_with_pepper(e))

    df = df.copy()
    df["email_encrypt"] = email_encrypt
    df["email_domain"] = domain.astype("string")

    return df


def load_dataset_from_row(row):
    doc_name = row.document_name.strip()
    sep = row.separator.strip()
    r_type = row.filetype.strip()
    if r_type == "CSV File":
        df = read_dataset(doc_name=doc_name, separator=sep, chunksize=None)
        return df

    df = read_textdata(
        doc_name=doc_name,
        columns=[c.strip() for c in row.columns.split(",")],
        separator=sep,
    )
    return df


def is_date_column(name: str) -> bool:
    n = name.strip().lower()
    date_token = re.compile(r"(?<![A-Za-z0-9])date(s)?(?![A-Za-z0-9])", re.IGNORECASE)
    columns = {
        "date",
        "create_date",
        "created_date",
        "modified_date",
        "creation_date",
        "strange_date",
        "strange_date_a",
        "strange_date_b",
        "strange_date_c",
        "last_modified_date",
    }

    return bool(date_token.search(n)) and n in columns


def build_mapping(df: pd.DataFrame, keywords: set[str]) -> dict[str, str]:
    mapping = {}
    for col in df.columns:
        col_norm = col.strip().lower()

        if is_date_column(col_norm):
            df[col] = normalize_date(df[col])
            mapping[col_norm] = infer_datatype(series=df[col], date_format=True)
        elif col_norm in keywords:
            mapping[col_norm] = infer_datatype(series=df[col], date_format=False)
    return mapping


PROFILE_A = {
    "@": "a",
    "4": "a",
    "0": "o",
    "1": "l",
    "!": "i",
    "3": "e",
    "5": "s",
    "7": "t",
    "$": "s",
}
PROFILE_B = {
    "@": "a",
    "4": "a",
    "0": "o",
    "1": "i",
    "!": "i",
    "3": "e",
    "5": "s",
    "7": "t",
    "$": "s",
}


def apply_leet(s: str, table: dict) -> str:
    if not isinstance(s, str):
        return s
    return s.translate(str.maketrans(table))


def process(parquet_in: str, parquet_out: str, profile: str):
    table = PROFILE_A if profile.upper() == "A" else PROFILE_B
    df = pd.read_parquet(parquet_in)
    base_col = "password_norm" if "password_norm" in df.columns else "password"
    df["password_leet"] = [apply_leet(x, table) for x in df[base_col]]
    df.to_parquet(parquet_out, index=False)

    changed = (df["password_leet"] != df[base_col]).sum()
    total = len(df)
    ratio = round(changed / total * 100, 2)
    print(f"{parquet_in}: {changed}/{total} ({ratio}%) modificadas")
