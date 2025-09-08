from __future__ import annotations
import math
import pickle
import os
from collections import Counter
from dataclasses import asdict
from typing import Iterable, Tuple, Dict, Any
from processing.configs.config import MarkovConfig
from utils import get_route


class MarkovNGram:
    def __init__(self, cfg: MarkovConfig):
        self.cfg = cfg
        self.ng_counts: Counter = Counter()
        self.ctx_counts: Counter = Counter()
        self.vocab: set[str] = set([cfg.start_token, cfg.end_token, cfg.unk_token])
        self.V: int = 0
        self.fitted: bool = False

    def _iter_ngrams(self, text: str):
        c = self.cfg
        seq = [c.start_token] * (c.n - 1) + list(text) + [c.end_token]
        for i in range(len(seq) - c.n + 1):
            ngram = tuple(seq[i : i + c.n])
            yield ngram[:-1], ngram[-1]

    def _map_unk(self, text: str) -> str:
        if not self.fitted:
            return text
        c = self.cfg
        return "".join(ch if ch in self.vocab else c.unk_token for ch in text)

    def fit(self, texts: Iterable[str]) -> "MarkovNGram":
        for t in texts:
            s = "" if t is None else str(t)
            self.vocab.update(list(s))
        self.V = len(self.vocab)
        for t in texts:
            s = "" if t is None else str(t)
            for ctx, tok in self._iter_ngrams(s):
                self.ng_counts[(ctx, tok)] += 1
                self.ctx_counts[ctx] += 1
        self.fitted = True
        return self

    def logprob(self, text: str) -> Tuple[float, int]:
        c = self.cfg
        s = self._map_unk("" if text is None else str(text))
        total_logp, T = 0.0, 0
        for ctx, tok in self._iter_ngrams(s):
            c_ct = self.ng_counts.get((ctx, tok), 0)
            c_ctx = self.ctx_counts.get(ctx, 0)
            p = (c_ct + c.alpha) / (c_ctx + c.alpha * self.V)
            if p <= 0.0:
                p = 1e-300

            T += 1
        return total_logp, T

    def score_many(self, texts: Iterable[str]) -> Iterable[Dict[str, Any]]:
        """
        Calcula metricas probabilísticas
        """
        for t in texts:
            lp, T = self.logprob(t)
            avg_lp = lp / max(T, 1)
            perp = math.exp(-avg_lp) if self.cfg.log_base == "e" else 2 ** (-avg_lp)
            yield {
                "markov_logprob": lp,
                "T": T,
                "avg_logprob_char": avg_lp,
                "perplexity": perp,
            }

    def save(self, path: str):
        """
        Guarda los resultados en un directorio especificado
            Params:
                - path (str): Ruta donde guardar el diccionario
        """
        p = get_route() / path
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "model": {
                        "ng_counts": self.ng_counts,
                        "ctx_counts": self.ctx_counts,
                        "vocab": self.vocab,
                        "V": self.V,
                        "fitted": self.fitted,
                    },
                    "config": self.cfg.to_dict(),
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    @staticmethod
    def load(path: str) -> "MarkovNGram":
        """
        Carga La configuración del archivo config.json
            Params:
                - path (str): Ruta del fichero
            Return:
                - m (MarkovNGram): Objeto con la configuración a aplicar
        """
        p = get_route() / path
        print(p)
        with open(p, "rb") as f:
            data = pickle.load(f)

        m = MarkovNGram(MarkovConfig(**data["config"]))
        m.ng_counts = data["model"]["ng_counts"]
        m.ctx_counts = data["model"]["ctx_counts"]
        m.vocab = data["model"]["vocab"]
        m.V = data["model"]["V"]
        m.fitted = data["model"]["fitted"]
        return m
