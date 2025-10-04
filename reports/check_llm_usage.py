import argparse
import json
import pathlib
import re
import sys

MARK_RE = re.compile(
    r"<!--\s*LLM_SECTION:(?P<section>[^;]+);\s*domain:(?P<dom>[^;]+);\s*used:(?P<used>true|false);\s*model:(?P<model>[^-]+)\s*-->"
)


def check_via_meta(meta_path: pathlib.Path):
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return meta.get("llm_usage")


def check_via_md(md_path: pathlib.Path):
    if not md_path.exists():
        return None
    text = md_path.read_text(encoding="utf-8")
    hits = list(MARK_RE.finditer(text))
    if not hits:
        return {"llm_enabled": None, "sections": {}, "model": None}
    sections = {
        m.group("section"): {
            "domain": m.group("dom"),
            "used": (m.group("used") == "true"),
        }
        for m in hits
    }
    # model aparece en cada comentario; toma el primero
    model = hits[0].group("model")
    # llm_enabled no está en el comentario; infiere: True si cualquier used==true
    enabled = any(v["used"] for v in sections.values())
    return {"llm_enabled": enabled, "sections": sections, "model": model}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True, help="Ruta al .md del informe")
    args = ap.parse_args()

    md_path = pathlib.Path(args.report)
    meta_path = md_path.with_suffix(".meta.json")

    usage = check_via_meta(meta_path)
    if usage is None:
        usage = check_via_md(md_path)

    if usage is None:
        print("No hay metadatos ni marcas LLM en el informe.")
        sys.exit(1)

    print(json.dumps(usage, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
