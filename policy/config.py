from __future__ import annotations
import dataclasses


@dataclasses.dataclass
class ScreeningConfig:
    threshold_count: int = 50
    threshold_datasets: int = 2
    hash_prefix_len: int = 8


@dataclasses.dataclass
class PolicyConfig:
    min_length: int = 12
    block_year: bool = True
    block_numeric_suffix_len: int = 4
    use_screening_flag: bool = True
    use_template_hot: bool = False
    template_topk: int = 100
    template_minshare: float = 0.01
    template_col: str = "template"
    weight_col: str | None = None
    min_domain_n: int = 50
    group_etld1: bool = True
