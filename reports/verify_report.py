import re
import json
import argparse
import pathlib
from reports.utils import normalize_number, load_facts, as_float

NUM_RE = re.compile(
    r"""
(?P<num>
  \b\d{1,3}(?:\.\d{3})*(?:,\d+)?%? |
  \b\d+(?:\.\d+)?%?
)
\s*
\[(?P<fid>[^\]]+)\]
""",
    re.VERBOSE,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", nargs="+", required=True)
    ap.add_argument("--report-md", required=True)
    ap.add_argument("--tolerance", type=float, default=0.005)
    ap.add_argument("--target-citation-rate", type=float, default=0.95)
    args = ap.parse_args()

    facts = load_facts(args.facts)
    md = pathlib.Path(args.report_md).read_text(encoding="utf-8")
    pairs = [(m.group("num"), m.group("fid")) for m in NUM_RE.finditer(md)]

    checked = 0
    ok = 0
    issues = []
    for raw, fid in pairs:
        checked += 1
        if fid not in facts:
            issues.append({"num": raw, "fact_id": fid, "reason": "fact_not_found"})
            continue
        val_md, is_pct = normalize_number(raw)
        v = as_float(facts[fid])
        if v is None:
            issues.append({"num": raw, "fact_id": fid, "reason": "fact_not_numeric"})
            continue
        # comparación relativa (o absoluta si v==0)
        if (v == 0 and abs(val_md) <= args.tolerance) or (
            v != 0 and abs(val_md - v) / abs(v) <= args.tolerance
        ):
            ok += 1
        else:
            issues.append(
                {
                    "num": raw,
                    "fact_id": fid,
                    "reason": f"value_mismatch (md={val_md}, fact={v})",
                }
            )

    rate = ok / checked if checked else 0.0
    status = (
        "PASS"
        if rate >= args.target_citation_rate
        and not any(i["reason"] == "fact_not_found" for i in issues)
        else "FAIL"
    )
    print(
        json.dumps(
            {
                "status": status,
                "checked": checked,
                "ok": ok,
                "rate": round(rate, 4),
                "issues": issues,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
