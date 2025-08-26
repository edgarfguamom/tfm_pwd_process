import pandas as pd
import argparse
import pathlib
from preprocessing.structure import PROFILE_B, PROFILE_A, PATTERNS
import re
from typing import Optional
import numpy as np
import json


def apply_leet(s: str, table: dict) -> str:
    if not isinstance(s, str):
        return s
    return s.translate(str.maketrans(table))


def column_normalization(
    df: pd.DataFrame, leet_type: str
) -> tuple[pd.DataFrame, float]:
    table = PROFILE_A if leet_type.upper() == "A" else PROFILE_B
    df["password_leet"] = [apply_leet(x, table) for x in df["password"]]
    ratio = float((df["password_leet"] != df["password"]).mean())

    return df, ratio


def detect_password_type(value: Optional[str]) -> str:
    """
    Detecta si un valor de contraseña es texto plano o un hash conocido.
    Retorna el tipo detectado (md5, bcrypt, sha256, etc.) o 'plaintext'.
    """

    if value is None:
        return "empty"
    if isinstance(value, float) and pd.isna(value):
        return "empty"

    s = str(value).strip()
    if s == "":
        return "empty"

    for name, rx in PATTERNS.items():
        if rx.match(s):
            return name

    if s.startswith("$"):
        return "hash-unknown"

    if re.match(r"^[A-Za-z0-9+/=]{16,}$", s) and len(s) >= 24:
        return "maybe-hash-base64"

    return "plaintext"
