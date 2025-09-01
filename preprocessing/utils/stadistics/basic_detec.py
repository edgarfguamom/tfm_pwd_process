import unicodedata
from typing import Dict

SYMBOL_CATS = {"Pc", "Pd", "Ps", "Pe", "Pi", "Pf", "Po", "Sm", "Sc", "Sk", "So"}


def _is_symbol(character: str, count_space: bool = False) -> bool:
    """
    Determina si el caracter enviado es un simbolo
        Params:
            - character (str): Caracter a revisar
            - count_space (bool): Bandera para determinar si el caracter es un espacio
        returns:
            - (bool): Bandera que indica el tipo de caracter
    """
    if character.isalnum():
        return False
    if character.isspace():
        return count_space
    return unicodedata.category(character) in SYMBOL_CATS


def class_features(s: str, *, count_space: bool = False) -> Dict[str, float]:
    """
    Recolecta todas las estadisticas que se han detectado
        Params:
            - s (str): Palabra a analizar
            - count_space (bool): Bandera para detecta si
        Return:
            - (dict(
                has_l (bool): existe letras minusculas
                has_u (bool): existe letras mayusculas
                has_d (bool): existen digitos
                has_s (bool): existen símbolos
                n_lower (int): número de letras minúsculas,
                n_upper (int): número de letras mayusculas,
                n_alpha (int): número de letras,
                n_digit (int): número de dígitos,
                n_symbol (int): número de símbolos,
                r_alpha (int): ratio de letras,
                r_digit (int): ratio de digitos,
                r_symbol (int): ratio de símbolos,
                classes_used (int): Total de tipos de caracter detectado,
                maxrun_L (int): número máximo de minúsculas seguidas
                maxrun_D (int): número máximo de digitos seguidos
                maxrun_S (int): número máximo de símbolos seguidos
                cls_transitions (int): número de veces que se ha cambiado de tipo de caracter,
                length (int): longitud de cadena a analizar,
              ))
    """

    chars = list(s or "")
    n = len(chars)

    has_l = any(c.islower() for c in chars)
    has_u = any(c.isupper() for c in chars)
    has_d = any(c.isdigit() for c in chars)
    has_s = any(_is_symbol(c, count_space=count_space) for c in chars)

    n_l = sum(c.islower() for c in chars)
    n_u = sum(c.isupper() for c in chars)
    n_a = sum(c.isalpha() for c in chars)
    n_d = sum(c.isdigit() for c in chars)
    n_s = sum(_is_symbol(c, count_space=count_space) for c in chars)

    # Plantilla L/D/S (sin distinguir mayúsculas)
    tpl = ["L" if c.isalpha() else ("D" if c.isdigit() else "S") for c in chars]

    def _max_run(tag: str) -> int:
        cur = mx = 0
        for t in tpl:
            if t == tag:
                cur += 1
                mx = max(mx, cur)
            else:
                cur = 0
        return mx

    transitions = sum(1 for i in range(len(tpl) - 1) if tpl[i] != tpl[i + 1])

    def r(x):
        return (x / n) if n else 0.0

    return {
        "has_l": has_l,
        "has_u": has_u,
        "has_d": has_d,
        "has_s": has_s,
        "n_lower": n_l,
        "n_upper": n_u,
        "n_alpha": n_a,
        "n_digit": n_d,
        "n_symbol": n_s,
        "r_alpha": r(n_a),
        "r_digit": r(n_d),
        "r_symbol": r(n_s),
        "classes_used": int(has_l) + int(has_u) + int(has_d) + int(has_s),
        "maxrun_L": _max_run("L"),
        "maxrun_D": _max_run("D"),
        "maxrun_S": _max_run("S"),
        "cls_transitions": transitions,
        "tpl": "+".join(tpl),
        "length": n,
    }
