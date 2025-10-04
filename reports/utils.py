import re
import json

LOCK_RE = re.compile(r"\[\[LOCK:.*?\]\]")


def build_user_prompt(
    section: str, facts_subset: dict, locked_text: str, domain: str | None
):
    facts_json = json.dumps(facts_subset, ensure_ascii=False, indent=2)
    target = f'Sección "{section}"'
    if domain:
        target += f" (dominio: {domain})"
    return (
        f"HECHOS (JSON, no inventes cifras):\n{facts_json}\n\n"
        f"TAREA: Redacta el {target} en 5–8 líneas, sin escribir cifras nuevas. "
        f"Refiérete a los datos de forma cualitativa. Mantén tono profesional.\n\n"
        f"Texto BLOQUEADO (no modificar):\n{locked_text}\n"
    )


def extract_locked(md_section: str) -> str:
    """Devuelve todas las líneas LOCK de la sección (para incluirlas en el prompt)."""
    locks = LOCK_RE.findall(md_section)
    return "\n".join(locks)


def normalize_number(s):
    is_percent = s.strip().endswith("%")
    digits = s.strip()[:-1] if is_percent else s.strip()
    digits = digits.replace(".", "").replace(",", ".")
    val = float(digits)
    return (val / 100.0 if is_percent else val), is_percent


def load_facts(paths):
    facts = {}
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                facts[obj["id"]] = obj
    return facts


def as_float(fact):
    v = fact["value"]
    try:
        return float(v)
    except:
        return None
