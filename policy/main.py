from __future__ import annotations
from pathlib import Path
from policy.utils import ensure_dir
from policy.parameters import build_arg_parser
from policy.handlers import handle_run, handle_risk, handle_sweep, handle_recommend


def main() -> None:
    commands = {
        "run": handle_run,
        "risk": handle_risk,
        "sweep": handle_sweep,
        "recommend": handle_recommend,
    }

    ap = build_arg_parser()
    args = ap.parse_args()

    outdir = Path(args.outdir)
    reports_dir = outdir / "reports"
    facts_dir = outdir / "facts"
    ensure_dir(reports_dir)
    ensure_dir(facts_dir)

    handler = commands.get(args.cmd)
    if not handler:
        ap.error("Comando no reconocido")

    handler(args, reports_dir, facts_dir)


if __name__ == "__main__":
    main()
