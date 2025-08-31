import pandas as pd
from preprocessing.structure import PROFILE_B, PROFILE_A, PATTERNS
import re
from typing import Optional, Tuple
import hmac
import unicodedata
from dotenv import load_dotenv
import hashlib
import os

import utils

load_dotenv()


EMAIL_KEY = os.getenv("EMAIL_KEY", "").encode()
PASS_KEY = os.getenv("PROJECT_KEY", "").encode()


def detect_password_type(value: Optional[str]) -> str:
    """
    Detecta si un valor de contraseña es texto plano o un hash conocido.
        Params:
            - value (Optional[str]): Cadena de texto o valor vacio a tratar
        Return:
            - (str): Tipo de dato detectado (md5, bcrypt, sha256, etc.) o 'plaintext'.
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


def _norm_nfkc_casefold(
    word: object, use_nfkc: bool = True, use_casefold: bool = True
) -> str:
    """
    Normaliza una cadena de caracteres empleando tecnicas de casefold y nfkc
    Params:
        - word (str): Palabra a examinar
        - use_nfkc (bool): Bandera para aplicar normalización mediante unicodedata
        - use_casefold (bool): Bandera para aplicar normalización mediante el formateo de texto
    Return:
        - s (str): palabra normalizada
    """
    if word is None:
        return ""
    s = str(word)
    if use_nfkc:
        s = unicodedata.normalize("NFKC", s)
    if use_casefold:
        s = s.casefold()
    return s


def column_normalization(
    df: pd.DataFrame,
    leet_type: str,
    *,
    use_nfkc: bool = True,
    use_casefold: bool = True,
) -> tuple[pd.DataFrame, float]:
    """
    Aplica procesos de normalización a una columna de un dataframe
    Params:
        - df (DataFrame): Dataframe a tratar
        - leet_type (str): Letra del conjunto de convención para tratar el texto mediante l33t
        - use_nfkc (bool): Bandera para aplicar normalización mediante unicodedata
        - use_casefold (bool): Bandera para aplicar normalización mediante el formateo de texto
    Return:
        - (tuple[Dataframe, float]): Tupla con el dataframe tratado y métricas de cambio con relación a la columna password
    """

    table = PROFILE_A if leet_type.upper() == "A" else PROFILE_B
    base = df["password"].map(lambda x: _norm_nfkc_casefold(x, use_nfkc, use_casefold))
    leet = base.map(lambda x: x.translate(table))
    out = df.copy()
    out["password_norm"] = base
    out["password_leet"] = leet
    out["password_changed"] = leet != df["password"]
    out["leet_changed_from_norm"] = leet != base
    ratio = float(out["password_changed"].mean())

    return out, ratio


def normalize_domain(raw_domain: str) -> Tuple[str, str]:
    """
    Devuelve (domain_norm_ascii, tld). Minúsculas, NFKC, IDNA (punycode).
    No aplica reglas por proveedor (evita sobre-normalizar).
    """
    s = (
        unicodedata.normalize("NFKC", str(raw_domain or "").strip())
        .casefold()
        .rstrip(".")
    )
    if not s:
        return "", ""
    # IDNA → ASCII (maneja dominios con Unicode)
    try:
        ascii_domain = s.encode("idna").decode("ascii")
    except Exception:
        ascii_domain = s  # fallback
    parts = ascii_domain.rsplit(".", 1)
    tld = parts[1] if len(parts) == 2 else ""
    return ascii_domain, tld


def normalize_email(raw: str) -> Tuple[str, str, str]:
    """NFKC + casefold + split local@domain (sin reglas específicas de proveedor)."""
    s = unicodedata.normalize("NFKC", str(raw or "").strip()).casefold()
    if "@" not in s:
        return "", "", ""
    local, domain = s.split("@", 1)
    domain_norm, _tld = normalize_domain(domain)
    return f"{local}@{domain_norm}", local, domain_norm


def hmac_sha256_hex(secret_key: bytes, value: str) -> str:
    return hmac.new(secret_key, value.encode("utf-8"), hashlib.sha256).hexdigest()


def make_email_id(raw_email: str) -> dict:
    email_norm, local, domain = normalize_email(raw_email)
    if not email_norm or not EMAIL_KEY:
        return {"email_id": None, "domain": domain, "tld": ""}
    domain_norm, tld = normalize_domain(domain)
    return {
        "email_id": hmac_sha256_hex(EMAIL_KEY, email_norm),
        "domain": domain_norm,
        "tld": tld,
    }


def make_password_id(raw_password: str) -> str | None:
    if not PASS_KEY:
        return None
    norm = unicodedata.normalize("NFKC", str(raw_password or ""))
    return hmac_sha256_hex(PASS_KEY, norm)


def slugify(name: str) -> str:
    s = name.lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s or "dataset"


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):  # 1 MB
            h.update(chunk)
    return h.hexdigest()


def make_dataset_id(name: str) -> str:
    p = utils.get_route() / "metadata" / name
    sha8 = file_sha256(str(p))[:8]
    slug = slugify(p.stem)  # p.ej. "fb-2020"
    return f"{slug}-{sha8}"  # fb-2020-9b1c2d3e
