from __future__ import annotations
from typing import Any, Dict, List


def build_screening_facts(
    screening_stats: Dict[str, Any], source: str
) -> List[Dict[str, Any]]:
    facts = []
    facts.append(
        {
            "fact_id": f"screening.total.{screening_stats['total_records']}",
            "category": "screening",
            "metric": "total_records",
            "value": screening_stats["total_records"],
            "unit": "rows",
            "confidence": 0.99,
            "computed_at": screening_stats["computed_at"],
            "source": source,
        }
    )
    facts.append(
        {
            "fact_id": f"screening.unique.{screening_stats['unique_passwords']}",
            "category": "screening",
            "metric": "unique_passwords",
            "value": screening_stats["unique_passwords"],
            "unit": "passwords",
            "confidence": 0.99,
            "computed_at": screening_stats["computed_at"],
            "source": source,
        }
    )
    facts.append(
        {
            "fact_id": "screening.rate.seen_in_breaches",
            "category": "screening",
            "metric": "seen_in_breaches_rate",
            "value": screening_stats["seen_in_breaches_rate"],
            "unit": "ratio",
            "confidence": 0.9,
            "computed_at": screening_stats["computed_at"],
            "source": source,
        }
    )
    for qk, qv in screening_stats.get("prevalence_quantiles", {}).items():
        facts.append(
            {
                "fact_id": f"screening.prevalence.q{str(qk).replace('.', '')}",
                "category": "screening",
                "metric": "prevalence_quantile",
                "quantile": float(qk),
                "value": qv,
                "unit": "count",
                "confidence": 0.9,
                "computed_at": screening_stats["computed_at"],
                "source": source,
            }
        )
    return facts


def build_policy_facts(
    policy_effects: Dict[str, Any], source: str
) -> List[Dict[str, Any]]:
    facts = []
    facts.append(
        {
            "fact_id": "policy.any.affected_rate",
            "category": "policy",
            "metric": "affected_rate_any_policy",
            "value": policy_effects["%_affected_any_policy"],
            "unit": "ratio",
            "confidence": 0.9,
            "computed_at": policy_effects["computed_at"],
            "source": source,
        }
    )
    for name, val in policy_effects.get("%_affected_per_policy", {}).items():
        facts.append(
            {
                "fact_id": f"policy.{name}.affected_rate",
                "category": "policy",
                "policy": name,
                "metric": "affected_rate",
                "value": val,
                "unit": "ratio",
                "confidence": 0.9,
                "computed_at": policy_effects["computed_at"],
                "source": source,
            }
        )
    return facts
