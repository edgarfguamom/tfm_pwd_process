import argparse
import yaml
from reports.facts import load_facts
import pathlib
from reports.render import render_template, second_pass_insert_llm, to_html
from reports.llm import LLMClient, load_prompts
from reports.generate_report import strip_locks, citations_to_footnotes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", nargs="+", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--domain")
    ap.add_argument("--config", default="configs/rag_config.yaml")
    ap.add_argument("--prompts", default="reports/templates/prompts.yaml")
    ap.add_argument(
        "--strip-locks",
        action="store_true",
        help="Genera un .pretty.md sin los marcadores [[LOCK: ...]]",
    )
    ap.add_argument(
        "--footnotes",
        action="store_true",
        help="Convierte [fact_id] a notas al pie en el .pretty.md (ejecuta el verificador antes)",
    )
    args = ap.parse_args()

    facts = load_facts(args.facts)
    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    prompts = yaml.safe_load(open(args.prompts, "r", encoding="utf-8"))

    first = render_template(args.template, facts, cfg, domain=args.domain)
    prompts = load_prompts(args.prompts)
    llm_client = LLMClient(cfg, prompts)

    final_md = second_pass_insert_llm(
        text=first,
        facts=facts,
        cfg=cfg,
        prompts=prompts,
        domain=args.domain,
        llm_client=llm_client,
    )

    out_path = pathlib.Path(args.out_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(final_md, encoding="utf-8")
    if args.strip_locks or args.footnotes:
        pretty = final_md
        if args.strip_locks:
            pretty = strip_locks(pretty)
        if args.footnotes:
            pretty = citations_to_footnotes(pretty, facts)

        pretty_path = out_path.with_suffix(".pretty.md")
        pretty_path.write_text(pretty, encoding="utf-8")

    if cfg.get("render", {}).get("html", False):
        try:
            to_html(str(out_path))
        except Exception as e:
            print(f"[WARN] Falló pandoc HTML: {e}")

    print(f"OK: {out_path}")


if __name__ == "__main__":
    main()
