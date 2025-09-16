from __future__ import annotations
from pathlib import Path


from policy.config import ScreeningConfig, PolicyConfig
from policy.io import load_inputs
from policy.screening import add_privacy_and_flags, compute_screening_flags
from policy.policies import simulate_policies
from policy.facts import build_screening_facts, build_policy_facts
from policy.utils import ensure_dir
from policy.parameters import build_arg_parser


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    outdir = Path(args.outdir)
    reports_dir = outdir / "policy" / "reports"
    facts_dir = outdir / "policy" / "facts"
    ensure_dir(reports_dir)
    ensure_dir(facts_dir)

    screen_cfg = ScreeningConfig(
        threshold_count=args.screen_threshold_count,
        threshold_datasets=args.screen_threshold_datasets,
        hash_prefix_len=args.hash_prefix_len,
    )
    pol_cfg = PolicyConfig(
        min_length=args.minlen,
        block_year=args.block_year,
        block_numeric_suffix_len=args.suffix_digits_ge,
        use_screening_flag=args.use_screening,
    )

    df = load_inputs(args.input, args.markov)
    df = add_privacy_and_flags(df, screen_cfg)
    df, screening_stats = compute_screening_flags(df, screen_cfg)
    policy_effects = simulate_policies(df, pol_cfg)

    # Guardado de evidencia
    with (reports_dir / "screening_stats.json").open("w", encoding="utf-8") as f:
        json.dump(screening_stats, f, ensure_ascii=False, indent=2)
    with (reports_dir / "policy_effects.json").open("w", encoding="utf-8") as f:
        json.dump(policy_effects, f, ensure_ascii=False, indent=2)

    # 5) Resultados JSONL
    scr_facts = build_screening_facts(
        screening_stats, source=str(reports_dir / "screening_stats.json")
    )
    pol_facts = build_policy_facts(
        policy_effects, source=str(reports_dir / "policy_effects.json")
    )
    write_jsonl(facts_dir / "screening.jsonl", scr_facts)
    write_jsonl(facts_dir / "policies.jsonl", pol_facts)


if __name__ == "__main__":
    main()
