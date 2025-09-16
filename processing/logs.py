from __future__ import annotations
import logging
import hashlib

def _basic_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return logger

def _noop(*args, **kwargs):
    return None

def sha256_digest(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def get_integrated_logger() -> logging.Logger:
    get_logger = None
    install_secret_redactor = None
    for mod in ("utils.logging", "core.logging", "app.logging", "logging_utils"):
        try:
            m = __import__(mod, fromlist=["get_logger", "install_secret_redactor"])
            get_logger = getattr(m, "get_logger", None) or get_logger
            install_secret_redactor = getattr(m, "install_secret_redactor", None) or install_secret_redactor
        except Exception:
            pass
    logger = (get_logger or _basic_logger)("markov")
    try:
        (install_secret_redactor or _noop)(logger)
    except Exception:
        pass
    return logger