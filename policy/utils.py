from __future__ import annotations
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List
import re


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digit_suffix_len(s: str) -> int:
    i = len(s) - 1
    while i >= 0 and s[i].isdigit():
        i -= 1
    return len(s) - 1 - i


def contains_year(s: str, current_year: int | None = None) -> bool:
    if current_year is None:
        current_year = dt.datetime.now().year
    patterns = [r"19\d{2}", r"20\d{2}", str(current_year)]
    return any(re.search(p, s) for p in patterns)


def sha1_hex(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
