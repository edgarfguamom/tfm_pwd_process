import json


from policy.config import ScreeningConfig, PolicyConfig
from policy.io import load_inputs
from policy.screening import add_privacy_and_flags, compute_screening_flags
from policy.policies import simulate_policies
from policy.facts import build_screening_facts, build_policy_facts
from policy.recommend import recommend_policy
from policy.sweeps import sweep_policies
from policy.risk import compute_risk_bands


def handle_run(args, reports_dir, facts_dir):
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

    with (reports_dir / "screening_stats.json").open("w", encoding="utf-8") as f:
        json.dump(screening_stats, f, ensure_ascii=False, indent=2)
    with (reports_dir / "policy_effects.json").open("w", encoding="utf-8") as f:
        json.dump(policy_effects, f, ensure_ascii=False, indent=2)

    scr_facts = build_screening_facts(
        screening_stats, source=str(reports_dir / "screening_stats.json")
    )
    pol_facts = build_policy_facts(
        policy_effects, source=str(reports_dir / "policy_effects.json")
    )
    write_jsonl(facts_dir / "screening.jsonl", scr_facts)
    write_jsonl(facts_dir / "policies.jsonl", pol_facts)

    print("flujo principal terminado")


def hundle_risk(args, reports_dir):
    df = load_inputs(args.input, args.markov)
    if "global_count" not in df.columns or "seen_in_breaches" not in df.columns:
        scr_cfg = ScreeningConfig()
        df = add_privacy_and_flags(df, scr_cfg)
        df, _ = compute_screening_flags(df, scr_cfg)
    df = compute_risk_bands(df)
    out = reports_dir / "risk_bands.parquet"
    df[["password_id", "risk_score", "risk_band"]].to_parquet(out, index=False)
    print(f"Risk generado en el directorio → {out}")


def handle_sweep(args, reports_dir):
    df = load_inputs(args.input, args.markov)
    df = add_privacy_and_flags(df, ScreeningConfig())
    df, _ = compute_screening_flags(df, ScreeningConfig())
    minlens = range(args.minlen_min, args.minlen_max + 1)
    suffixes = range(args.suffix_min, args.suffix_max + 1)
    swdf = sweep_policies(df, minlens, suffixes)
    out = reports_dir / "sensitivity_policies.parquet"
    swdf.to_parquet(out, index=False)
    print(f"Sweep generado en el directorio → {out}")


def handle_recommend(args, reports_dir):
    df = load_inputs(args.input, args.markov)
    df = add_privacy_and_flags(df, ScreeningConfig())
    df, _ = compute_screening_flags(df, ScreeningConfig())
    swdf = sweep_policies(df)
    rec = recommend_policy(swdf, max_affected=args.max_affected)
    with (reports_dir / "policy_recommendation.json").open("w", encoding="utf-8") as f:
    json.dump(rec, f, ensure_ascii=False, indent=2)
    write_jsonl(facts_dir / "recommendation.jsonl", [{
    "fact_id": "policy.recommendation",
    "category": "policy",
    "metric": "recommended_combo",
    "value": rec,
    }])
    print(f"✅ recommend → {reports_dir/'policy_recommendation.json'}")
