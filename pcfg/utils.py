from pathlib import Path
import glob
import pandas as pd
from utils import get_route
import numpy as np


def run_class(ch: str) -> str:
    if ch.isalpha():
        return "L"
    if ch.isdigit():
        return "D"
    return "S"


def split_runs(s: str):
    if not isinstance(s, str) or not s:
        return []
    out, last, buf = [], None, []
    for ch in s:
        c = run_class(ch)
        if c != last and buf:
            out.append((last, "".join(buf)))
            buf = [ch]
            last = c
        else:
            buf.append(ch)
            last = c
    if buf:
        out.append((last, "".join(buf)))
    return out  # list[(class, token)]


def template_of(s: str) -> str:
    runs = split_runs(s)
    return " ".join([f"{c}+" for c, _ in runs]) if runs else "UNK"


def is_plaintext(x) -> bool:
    try:
        return x == "plaintext"
    except Exception:
        return True


def read_any(path: str, fields=None, require_all=True) -> pd.DataFrame:
    """
    Lee uno o varios .parquet. Si 'path' es un directorio, concatena todos los *.parquet (ordenados).
    - fields: lista de columnas a traer (lee solo esas).
    - require_all: si True, falla si algún archivo no tiene todas las columnas pedidas.
    """
    base = get_route()
    p = base / Path(path)

    if p.is_dir():
        files = sorted(glob.glob(str(p / "*.parquet")))
        if not files:
            raise SystemExit(f"No se encontraron .parquet en: {p}")
    else:
        if not p.exists():
            raise SystemExit(f"No existe: {p}")
        files = [str(p)]

    dfs = []
    missing = []
    for f in files:
        df = pd.read_parquet(f, columns=fields if fields else None)
        if fields:
            faltan = [c for c in fields if c not in df.columns]
            if faltan:
                missing.append((f, faltan))
        dfs.append(df)

    if missing and require_all:
        detalle = "\n".join(f"- {f}: falta {cols}" for f, cols in missing)
        raise SystemExit(f"Columnas faltantes:\n{detalle}")

    out = pd.concat(dfs, ignore_index=True)
    return out


def safe_exp(x):
    x = np.asarray(x, dtype=float)
    x = np.clip(x, -745.0, 100.0)
    return np.exp(x)


def proxy_coverage(probs: np.ndarray, Ns: np.ndarray) -> pd.DataFrame:
    probs = probs.reshape(-1, 1)
    out = []
    for N in Ns:
        log1m_p = np.log1p(-probs)  # log(1 - p), estable para p pequeño
        term = np.exp(N * log1m_p)  # (1 - p)^N
        cov = (1.0 - term).mean()
        out.append({"N": int(N), "coverage": float(cov)})
    return pd.DataFrame(out)
