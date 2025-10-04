from __future__ import annotations
import os
import time
import re
import json
from typing import Dict, Any, Optional
import yaml
from openai import OpenAI
from openai import (
    APIConnectionError,
    APIStatusError,
    RateLimitError,
    InternalServerError,
)
from dotenv import load_dotenv

load_dotenv()

LOCK_RE = re.compile(r"\[\[LOCK:.*?\]\]", re.DOTALL)


def load_prompts(prompts_path: str) -> Dict[str, Any]:
    with open(prompts_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def strip_numbers_outside_locks(text: str) -> str:
    """
    Extra defensa: elimina números y porcentajes fuera de bloques LOCK.
    Mantiene intactos los [[LOCK: ...]].
    - Sustituye dígitos aislados y patrones tipo '12%', '2024' por 'X'.
    - No toca años o ids dentro de LOCK.
    """
    segments = []
    idx = 0
    for m in LOCK_RE.finditer(text):
        free = text[idx : m.start()]
        free = re.sub(r"(?<!\d)\d{1,4}(?:[.,]\d+)?%?", "X", free)
        segments.append(free)
        segments.append(m.group(0))
        idx = m.end()
    # cola final
    tail = text[idx:]
    tail = re.sub(r"(?<!\d)\d{1,4}(?:[.,]\d+)?%?", "X", tail)
    segments.append(tail)
    return "".join(segments)


class LLMClient:
    def __init__(self, cfg: Dict[str, Any], prompts: Dict[str, Any]):
        self.cfg = cfg
        self.prompts = prompts

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY no está definido. Configúralo como variable de entorno "
                "o en un .env "
            )
        self.client = OpenAI(api_key=api_key)

        llm = cfg.get("llm", {})
        self.api = llm.get("api", "chat_completions")  # o "responses"
        self.model = llm.get("model", "gpt-4o-mini")
        self.temperature = float(llm.get("temperature", 0.2))
        self.max_tokens = int(llm.get("max_tokens", 500))
        self.timeout_s = int(llm.get("timeout_s", 30))
        self.max_retries = int(llm.get("max_retries", 2))

        # prompts base
        self.system_prompt = prompts.get("system", "")
        self.examples_correct = prompts.get("examples", {}).get("correcto", "")
        self.examples_incorrect = prompts.get("examples", {}).get("incorrecto", "")

    # ------------------- API wrappers -------------------

    def _call_chat_completions(self, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user},
                # opcional: incluir ejemplos como "assistant" o "system"
                {
                    "role": "system",
                    "content": f"Ejemplo correcto:\n{self.examples_correct}",
                },
                {
                    "role": "system",
                    "content": f"Ejemplo incorrecto (NO HACER):\n{self.examples_incorrect}",
                },
            ],
            timeout=self.timeout_s,
        )
        return resp.choices[0].message.content or ""

    def _call_responses(self, user: str) -> str:
        resp = self.client.responses.create(
            model=self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
            input=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user},
                {
                    "role": "system",
                    "content": f"Ejemplo correcto:\n{self.examples_correct}",
                },
                {
                    "role": "system",
                    "content": f"Ejemplo incorrecto (NO HACER):\n{self.examples_incorrect}",
                },
            ],
            timeout=self.timeout_s,
        )
        # helper: output_text (disponible en SDK moderno)
        try:
            return resp.output_text  # tipo string
        except Exception:
            # fallback: concatenar partes
            if hasattr(resp, "output") and isinstance(resp.output, list):
                return "".join([p.get("content", "") for p in resp.output])
            return ""

    def _retry_loop(self, fn, *args, **kwargs) -> str:
        backoff = 1.5
        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                return fn(*args, **kwargs)
            except (
                APIConnectionError,
                APIStatusError,
                RateLimitError,
                InternalServerError,
            ) as e:
                last_err = e
                if attempt >= self.max_retries:
                    break
                time.sleep(backoff**attempt)
        raise last_err

    def generate_narrative(
        self,
        *,
        section: str,
        locked_text: str,
        facts_subset: Dict[str, Any],
        domain: Optional[str] = None,
    ) -> str:
        """
        Devuelve narrativa SIN números. Aplícale siempre el verificador luego.
        """
        target = f'Sección "{section}"'
        if domain:
            target += f" (dominio: {domain})"

        facts_json = json.dumps(facts_subset, ensure_ascii=False, indent=2)
        user_prompt = (
            f"HECHOS (JSON, no inventes cifras):\n{facts_json}\n\n"
            f"TAREA: Redacta el {target} en 5–8 líneas, sin escribir cifras nuevas ni porcentajes. "
            f"Refiérete a los datos de forma cualitativa. Mantén tono profesional para RR. HH.\n\n"
            f"Texto BLOQUEADO (no modificar ni reordenar):\n{locked_text}\n"
            "REGLAS:\n"
            "- PROHIBIDO escribir números (años, cantidades, %). Si necesitas referirte a una cifra, hazlo en abstracto.\n"
            "- Mantén cada idea en 1–2 oraciones; puedes usar viñetas.\n"
        )

        if self.api == "responses":
            fn = self._call_responses
        else:
            fn = self._call_chat_completions

        raw = self._retry_loop(fn, user_prompt)
        safe = strip_numbers_outside_locks(raw)
        return safe.strip()
