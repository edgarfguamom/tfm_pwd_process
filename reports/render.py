import pathlib
import subprocess
from jinja2 import Environment, FileSystemLoader
from reports.facts import FactsView
from reports.llm import LLMClient, load_prompts
from reports.utils import build_user_prompt
import re


def render_template(template_path, facts, cfg, **kwargs):
    env = Environment(loader=FileSystemLoader(str(pathlib.Path(template_path).parent)))
    tmpl = env.get_template(pathlib.Path(template_path).name)

    fv = FactsView(facts)

    def section_llm(section_name, domain=None):
        return f"{{{{__LLM_SECTION__:{section_name}:{domain or ''} }}}}"

    text = tmpl.render(
        f=fv.f,
        pct=fv.pct,
        list_templates=fv.list_templates,
        f_exists=fv.f_exists,
        section_llm=section_llm,
        domain=kwargs.get("domain"),
    )
    return text


def second_pass_insert_llm(
    text: str, facts: dict, cfg: dict, prompts: dict, domain: str | None, llm_client
):
    out = []
    marker_re = re.compile(
        r"\{\{__LLM_SECTION__:(?P<section>[^:}]+):(?P<domain>[^}]*)\s\}\}"
    )
    lines = text.splitlines()
    for line in lines:
        m = marker_re.match(line.strip())
        if not m:
            out.append(line)
            continue

        section_name = m.group("section")
        dom = m.group("domain") or None

        locked_text = "\n".join(
            [l for l in text.splitlines() if l.strip().startswith("[[LOCK:")]
        )

        facts_subset = {
            k: v["value"]
            for k, v in facts.items()
            if k.startswith("glob/") or (dom and k.startswith(f"dom:{dom}/"))
        }

        narrative = llm_client.generate_narrative(
            section=section_name,
            locked_text=locked_text,
            facts_subset=facts_subset,
            domain=dom,
        )
        out.append(narrative)
    return "\n".join(out)


def to_html(md_path):
    html_path = pathlib.Path(md_path).with_suffix(".html")
    subprocess.run(["pandoc", md_path, "-o", html_path], check=True)
    return str(html_path)
