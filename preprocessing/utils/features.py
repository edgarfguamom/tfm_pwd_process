import pandas as pd

SYMBOLS = set(r"!@#$%^&*()-_=+[]{};:'\",.<>/?\|`~ ")


def classes_flags(s: str):
    has_l = any(c.islower() for c in s)
    has_u = any(c.isupper() for c in s)
    has_d = any(c.isdigit() for c in s)
    has_s = any(c in SYMBOLS for c in s)
    return has_l, has_u, has_d, has_s


def digit_suffix_len(s: str) -> int:
    i = len(s) - 1
    while i >= 0 and s[i].isdigit():
        i -= 1
    return len(s) - 1 - i


def max_run_len(s: str) -> int:
    if not s:
        return 0
    best = cur = 1
    for i in range(1, len(s)):
        if s[i] == s[i - 1]:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return best


def bigram_diversity(s: str) -> float:
    if len(s) < 2:
        return 0.0
    seen = {s[i : i + 2] for i in range(len(s) - 1)}
    return len(seen) / (len(s) - 1)


def compute_features(df: pd.DataFrame, col: str) -> pd.DataFrame:
    s = df[col].astype(str)
    flags = s.apply(classes_flags)
    df_feat = pd.DataFrame(
        {
            "length": s.str.len(),
            "has_lower": flags.apply(lambda t: t[0]),
            "has_upper": flags.apply(lambda t: t[1]),
            "has_digit": flags.apply(lambda t: t[2]),
            "has_symbol": flags.apply(lambda t: t[3]),
        }
    )
    df_feat["classes"] = (
        df_feat[["has_lower", "has_upper", "has_digit", "has_symbol"]]
        .sum(axis=1)
        .astype(int)
    )

    df_feat["digit_suffix_len"] = s.apply(digit_suffix_len).astype(int)
    df_feat["ends_with_digits"] = df_feat["digit_suffix_len"] >= 2

    df_feat["max_run_len"] = s.apply(max_run_len).astype(int)
    df_feat["distinct_chars"] = s.apply(lambda x: len(set(x))).astype(int)
    df_feat["char_diversity"] = df_feat["distinct_chars"] / df_feat["length"].clip(
        lower=1
    )

    df_feat["bigram_diversity"] = s.apply(bigram_diversity)

    # reusar si ya existen en df
    for colname in ["has_year", "starts_with_letter", "has_symbol"]:
        if colname in df.columns and colname not in df_feat.columns:
            df_feat[colname] = df[colname]

    return df_feat
