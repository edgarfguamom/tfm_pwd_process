import json
import re

LOCK_LINE_RE = re.compile(r"^\s*\[\[LOCK:\s*(.*?)\s*\]\]\s*$")
FACT_ID_RE = re.compile(r"\[([^\]\s]+/[^\]]+)\]")


def strip_locks(md_text: str) -> str:
    """Elimina los marcadores [[LOCK: ...]] conservando el contenido interno."""
    out_lines = []
    for line in md_text.splitlines():
        m = LOCK_LINE_RE.match(line)
        if m:
            out_lines.append(m.group(1))  # solo el contenido
        else:
            out_lines.append(line)
    # compactar dobles saltos en exceso
    cleaned = "\n".join(out_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip() + "\n"
    return cleaned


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


def fmt_value(fact):
    if not fact:
        return "Dato no disponible [MISSING]"
    v = fact["value"]
    dt = fact.get("dtype", "str")
    if dt == "percent":
        try:
            return f"{float(v) * 100:.1f}%"
        except:
            return "Dato no disponible [MISSING]"
    if dt == "float":
        try:
            return f"{float(v):.2f}"
        except:
            return "Dato no disponible [MISSING]"
    return str(v)


def citations_to_footnotes(md_text: str, facts_dict: dict):
    """
    Convierte [fact_id] a notas al pie [^n] y agrega una sección 'Referencias de hechos'.
    - facts_dict es el índice de facts por id (el dict que ya cargas en generate_report.py).
    """
    footnotes = []
    index = {}  # fact_id -> n

    def repl(m):
        fid = m.group(1)
        if fid not in index:
            n = len(footnotes) + 1
            index[fid] = n
            fact = facts_dict.get(fid, {})
            src = fact.get("source", "N/A")
            notes = fact.get("notes", "")
            scope = fact.get("scope", "")
            metric = fact.get("metric", "")
            footnotes.append((n, fid, scope, metric, src, notes))
        return f"[^{index[fid]}]"

    body = FACT_ID_RE.sub(repl, md_text)

    if not footnotes:
        return body  # nada que hacer

    # Construir sección de referencias (al final)
    lines = [body, "\n---\n", "## Referencias de hechos\n"]
    for n, fid, scope, metric, src, notes in footnotes:
        extra = f" — {notes}" if notes else ""
        lines.append(f"[^{n}]: `{fid}` ({scope}/{metric}), fuente: {src}{extra}")
    return "\n".join(lines).rstrip() + "\n"


class FactsView:
    def __init__(self, facts):
        self.facts = facts

    def f(self, fid):
        return fmt_value(self.facts.get(fid))

    def pct(self, fid):
        fact = self.facts.get(fid)
        if not fact:
            return "Dato no disponible [MISSING]"
        try:
            return f"{float(fact['value']) * 100:.1f}%"
        except:
            return "Dato no disponible [MISSING]"

    def list_templates(self, fid, k=5):
        fact = self.facts.get(fid)
        if not fact:
            return "Dato no disponible [MISSING]"
        val = fact["value"]
        if isinstance(val, list):
            return ", ".join(map(str, val[:k]))
        return str(val)

    def f_exists(self, fid):
        return fid in self.facts
