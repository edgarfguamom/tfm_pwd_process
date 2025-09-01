from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import zstandard as zstd
import pickle
from typing import Dict, Iterable, Mapping, Set
from collections import Counter, defaultdict


class AddK:
    def __init__(self, k: float, alphabet: Set[str]):
        self.k = float(k)
        self.alphabet = set(alphabet)
        self.V = len(self.alphabet)

    @property
    def name(self) -> str:
        return "addk"

    def meta(self) -> dict:
        return {"name": self.name, "k": self.k}

    def prepare(self, ctx_counts: Mapping[str, Counter]):
        return

    def prob(
        self, num_ctx: Mapping[str, int], total: int, ch: str, ctx: str | None = None
    ) -> float:
        if self.V == 0:
            return 1.0
        num = num_ctx.get(ch, 0) + self.k
        den = total + self.k * self.V
        if den <= 0:
            return 1.0 / self.V
        return num / den


@dataclass
class ModelMeta:
    n: int
    bos_eos: bool
    alphabet: str  # guardamos como string ordenada para estabilidad
    smoother: dict  # {"name": ..., ...params}
    created_at: str
    version: str
    seed: int | None = None
    train_hash: str | None = None  # sha256 opcional del corpus de entrenamiento
