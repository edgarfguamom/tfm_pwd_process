from preprocessing.utils.utils import PROFILE_A, PROFILE_B
import math
from collections import Counter
import pandas as pd

PAD_L = "^"  # BOS
PAD_R = "$"  # EOS


def bigram_stats_from_text(text: str, pad_edges: bool = True):
    """
    Determina una serie de estadísticas segun el texto
        Params:
            - text (str): texto a tratar
            - pad_edges (bool): Bandera
        Return:
            - (dict(
                unique_ratio: str,
                simpson=simpson,
                H=H,
                Hnorm=Hnorm,
                Hc=Hc,
                Hc_norm=Hc_norm,
                alphabet_size=A,
                ))
    """
    u = list(str(text))
    if pad_edges:
        u = [PAD_L] + u + [PAD_R]
    if len(u) < 2:
        return dict(
            unique_ratio=0.0,
            simpson=0.0,
            H=0.0,
            Hnorm=0.0,
            Hc=0.0,
            Hc_norm=0.0,
            alphabet_size=len(set(u)),
        )
    bigrams = [u[i] + u[i + 1] for i in range(len(u) - 1)]
    N = len(bigrams)
    C = Counter(bigrams)
    ps = [c / N for c in C.values()]
    unique_ratio = len(C) / N
    simpson = 1 - sum(p * p for p in ps)
    H = -sum(p * math.log(p, 2) for p in ps)
    A = len(set(u))
    D = min(N, A * A)
    Hnorm = (H / math.log(D, 2)) if D > 1 else 0.0

    # Entropía condicional H(X2|X1)
    left = [b[0] for b in bigrams]
    left_counts = Counter(left)
    trans = {}
    for b in bigrams:
        a, nxt = b[0], b[1]
        trans.setdefault(a, Counter())[nxt] = (
            trans.setdefault(a, Counter()).get(nxt, 0) + 1
        )
    Hc = 0.0
    for a, cnt in left_counts.items():
        ps_a = [c / cnt for c in trans[a].values()]
        Ha = -sum(p * math.log(p, 2) for p in ps_a)
        Hc += (cnt / N) * Ha
    Hc_norm = (Hc / math.log(A, 2)) if A > 1 else 0.0
    return dict(
        unique_ratio=unique_ratio,
        simpson=simpson,
        H=H,
        Hnorm=Hnorm,
        Hc=Hc,
        Hc_norm=Hc_norm,
        alphabet_size=A,
    )


def template_of(s: str) -> str:
    out = []
    for ch in str(s):
        if ch.isalpha():
            out.append("L")
        elif ch.isdigit():
            out.append("D")
        else:
            out.append("S")
    return "".join(out)


def extract_bigram_features_row(pwd: str) -> dict:
    # sobre caracteres normalizados + l33t (ya en df['password_leet'])
    stats = bigram_stats_from_text(pwd, pad_edges=True)
    # sobre plantilla L/D/S
    tpl = template_of(pwd)
    tpl_stats = bigram_stats_from_text(tpl, pad_edges=True)
    return {
        "bi_unique_ratio": stats["unique_ratio"],
        "bi_simpson": stats["simpson"],
        "bi_Hnorm": stats["Hnorm"],
        "bi_Hc_norm": stats["Hc_norm"],
        "alphabet_size": stats["alphabet_size"],
        "tpl_Hnorm": tpl_stats["Hnorm"],
        "tpl_Hc_norm": tpl_stats["Hc_norm"],
    }


def add_bigram_features(df):
    feats = df["password_leet"].map(extract_bigram_features_row)
    feats_df = pd.DataFrame(list(feats))
    return pd.concat([df, feats_df], axis=1)
