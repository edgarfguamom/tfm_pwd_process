from __future__ import annotations
from pathlib import Path
import json

from policy.config import ScreeningConfig, PolicyConfig
from policy.io import load_inputs
from policy.screening import add_privacy_and_flags, compute_screening_flags
from policy.policies import simulate_policies, add_template_hot_flag
from policy.facts import build_screening_facts, build_policy_facts
from policy.recommend import recommend_policy
from policy.sweeps import sweep_policies
from policy.risk import compute_risk_bands
from policy.utils import write_jsonl


def handle_risk(args, reports_dir: Path, facts_dir: Path) -> None:
    df = load_inputs(args.input, args.markov)
    if "global_count" not in df.columns or "seen_in_breaches" not in df.columns:
        scr_cfg = ScreeningConfig()
        df = add_privacy_and_flags(df, scr_cfg)
        df, _ = compute_screening_flags(df, scr_cfg)
    df = compute_risk_bands(df)
    out = reports_dir / "risk_bands.parquet"
    df[["password_id", "risk_score", "risk_band"]].to_parquet(out, index=False)
    print(f"Risk generado → {out}")


def handle_run(args, reports_dir: Path, facts_dir: Path) -> None:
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
        use_template_hot=args.use_template_hot,
        template_topk=args.pcfg_topk,
        template_minshare=args.pcfg_minshare,
        template_col=args.pcfg_template_col,
        weight_col=args.weight_col,
        min_domain_n=args.min_domain_n,
        group_etld1=not args.no_etld1,
    )

    df = load_inputs(args.input, args.markov)

    tpl_info = None
    if pol_cfg.use_template_hot:
        df, tpl_info = add_template_hot_flag(df, pol_cfg)
        if tpl_info:
            print(
                f"[template_hot] hot_templates={tpl_info.get('hot_templates')} "
                f"hot_share_sum={tpl_info.get('hot_share_sum'):.4f}"
            )

    print("template col:", pol_cfg.template_col)  # debería ser 'template'
    print("n_templates:", df["template"].nunique())
    print("template_hot_rate:", df["template_hot"].mean())
    print(tpl_info)  # mira hot_templates y hot_share_sum

    df = add_privacy_and_flags(df, screen_cfg)
    df, screening_stats = compute_screening_flags(
        df, screen_cfg, weight_col=args.weight_col
    )
    policy_effects = simulate_policies(df, pol_cfg)

    (reports_dir / "screening_stats.json").write_text(
        json.dumps(screening_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (reports_dir / "policy_effects.json").write_text(
        json.dumps(policy_effects, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    scr_facts = build_screening_facts(
        screening_stats, source=str(reports_dir / "screening_stats.json")
    )
    pol_facts = build_policy_facts(
        policy_effects, source=str(reports_dir / "policy_effects.json")
    )
    write_jsonl(facts_dir / "screening.jsonl", scr_facts)
    write_jsonl(facts_dir / "policies.jsonl", pol_facts)

    print("Flujo principal terminado")


def handle_sweep(args, reports_dir: Path, facts_dir: Path) -> None:
    df = load_inputs(args.input, args.markov)

    if args.use_template_hot:
        df, _ = add_template_hot_flag(
            df,
            PolicyConfig(
                template_topk=args.pcfg_topk,
                template_minshare=args.pcfg_minshare,
                template_col=args.pcfg_template_col,  # tras normalize_columns suele ser "template"
                weight_col=args.weight_col,
                use_template_hot=True,
            ),
        )

    scr_cfg = ScreeningConfig(
        threshold_count=getattr(args, "screen_threshold_count", 50),
        threshold_datasets=getattr(args, "screen_threshold_datasets", 2),
        hash_prefix_len=getattr(args, "hash_prefix_len", 8),
    )
    df = add_privacy_and_flags(df, scr_cfg)
    df, _ = compute_screening_flags(df, scr_cfg, weight_col=args.weight_col)

    high_mask = None
    if "risk_band" in df.columns:
        high_mask = df["risk_band"].astype(str).eq("high")
    elif "perplexity" in df.columns:
        df = compute_risk_bands(df)  # añade risk_score/risk_band
        high_mask = df["risk_band"].astype(str).eq("high")

    minlens = range(args.minlen_min, args.minlen_max + 1)
    suffixes = range(args.suffix_min, args.suffix_max + 1)

    use_tpl_opts = (True, False) if args.use_template_hot else (False,)

    swdf = sweep_policies(
        df,
        minlen_range=minlens,
        suffix_range=suffixes,
        use_template_opts=use_tpl_opts,
        high_mask=high_mask,
        # block_year_opts / use_screening_opts se quedan con sus defaults (True, False)
    )

    out = reports_dir / "sensitivity_policies.parquet"
    swdf.to_parquet(out, index=False)
    print(f"Sweep generado → {out}")


def handle_recommend(args, reports_dir: Path, facts_dir: Path) -> None:
    df = load_inputs(args.input, args.markov)

    if getattr(args, "use_template_hot", False):
        print("uso de plantillas")
        df, tpl_info = add_template_hot_flag(
            df,
            PolicyConfig(
                use_template_hot=True,
                template_col=getattr(args, "pcfg_template_col", "template"),
                template_topk=getattr(args, "pcfg_topk", 50),
                template_minshare=getattr(args, "pcfg_minshare", 0.01),
                weight_col=getattr(args, "weight_col", None),
            ),
        )
        print(
            f"[recommend] template_hot_rate={float(df['template_hot'].mean()):.4f} | {tpl_info}"
        )

    scr_cfg = ScreeningConfig(
        threshold_count=getattr(args, "screen_threshold_count", 50),
        threshold_datasets=getattr(args, "screen_threshold_datasets", 2),
        hash_prefix_len=getattr(args, "hash_prefix_len", 8),
    )
    df = add_privacy_and_flags(df, scr_cfg)
    df, _ = compute_screening_flags(
        df, scr_cfg, weight_col=getattr(args, "weight_col", None)
    )

    df = compute_risk_bands(df)

    high_mask = (
        df["risk_band"].astype(str).eq("high") if "risk_band" in df.columns else None
    )

    minlens = range(getattr(args, "minlen_min", 8), getattr(args, "minlen_max", 11) + 1)
    suffixes = range(getattr(args, "suffix_min", 4), getattr(args, "suffix_max", 6) + 1)
    use_tpl_opts = (True, False) if args.use_template_hot else (False,)

    swdf = sweep_policies(
        df,
        minlen_range=minlens,
        suffix_range=suffixes,
        use_template_opts=use_tpl_opts,
        high_mask=high_mask,
    )

    sweep_out = reports_dir / "sensitivity_for_recommend.parquet"
    swdf.to_parquet(sweep_out, index=False)
    print(f"[recommend] sweep guardado en → {sweep_out}")
    print(f"[recommend] min(affected_any) = {float(swdf['affected_any'].min()):.4f}")

    rec = recommend_policy(
        swdf,
        max_affected=getattr(args, "max_affected", 0.50),
        minlen_floor=getattr(args, "recommend_minlen_floor", 9),
        suffix_floor=getattr(args, "recommend_suffix_floor", 5),
        prefer_screening=False,
        prefer_year=True,
    )

    (reports_dir / "policy_recommendation.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_jsonl(
        facts_dir / "recommendation.jsonl",
        [
            {
                "fact_id": "policy.recommendation",
                "category": "policy",
                "metric": "recommended_combo",
                "value": rec,
            }
        ],
    )
    print(f"Recomendación → {reports_dir / 'policy_recommendation.json'}")
