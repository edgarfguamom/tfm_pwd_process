import argparse
import json
import pathlib
import subprocess
import re
import yaml
from jinja2 import Environment, FileSystemLoader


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
