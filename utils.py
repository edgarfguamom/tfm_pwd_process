from pathlib import Path


def get_route():
    return Path(__file__).resolve().parents[0]
