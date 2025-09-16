from __future__ import annotations
from dataclasses import dataclass, asdict
import json
from utils import get_route


@dataclass
class MarkovConfig:
    """
    Clase con los parametros a realizar el test
    """

    # Parametros base
    n: int = 5
    alpha: float = 0.5
    start_token: str = "\u0002"
    end_token: str = "\u0003"
    unk_token: str = "\u0001"
    field: str = "password_leet"
    log_base: str = "e"

    @staticmethod
    def load(path: str) -> "MarkovConfig":
        """
        Cargar la configuracíón del fichero json
            Params:
                - path (str): ruta del fichero
        """
        p = get_route() / path
        print(p)
        with open(p, "r", encoding="utf-8") as f:
            return MarkovConfig(**json.load(f))

    def to_dict(self):
        """
        convertir a diccionario la clase
        """
        return asdict(self)
