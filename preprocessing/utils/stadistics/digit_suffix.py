import re
from typing import Dict, Optional

YEAR_MIN, YEAR_MAX = 1900, 2099


def digit_suffix_len(s: str) -> int:
    """
    Cuenta la longitud del sufijo de dígitos al final de la cadena.
        Params:
            - s (str): texto a examinar

        Return:
            - (int): Número detectado, en caso de no encontrarlo lanza 0
    """
    if not str(s):
        return 0
    m = re.search(r"(\d+)$", str(s))
    return len(m.group(1)) if m else 0


def trailing_digit_features(
    normalized_pwd: str,
) -> Dict[str, Optional[int | bool | str]]:
    """
    Extrae features posicionales sobre el sufijo numérico de una contraseña YA normalizada.
        Params:
            - normalized_pwd (str): contraseña ya normalizada

        Return:
            - dict(str, Optional[int | bool |str]):
                - suffix_d_len (int): nº de dígitos consecutivos al final.
                - suffix_is_year (bool): True si el sufijo son 4 dígitos en [1900,2099].
                - suffix_year_decade (str|None): '1990s','2000s','2010s', etc. Solo si es año; None en caso contrario.
                - suffix_d_bucket (byte): 0 (sin sufijo), 1,2,3,4, 5 (≥5).
    """
    n = digit_suffix_len(normalized_pwd or "")
    if n == 0:
        return {
            "suffix_d_len": 0,
            "suffix_is_year": False,
            "suffix_year_decade": None,
            "suffix_d_bucket": 0,
        }

    bucket = n if n <= 4 else 5

    # Para Patron de años
    is_year = False
    decade = None
    if n == 4:
        digits = normalized_pwd[-4:]
        # ya sabemos que son dígitos; comprobamos rango
        y = int(digits)
        if YEAR_MIN <= y <= YEAR_MAX:
            is_year = True
            decade = f"{(y // 10) * 10}s"

    return {
        "suffix_d_len": n,
        "suffix_is_year": is_year,
        "suffix_year_decade": decade,
        "suffix_d_bucket": bucket,
    }
