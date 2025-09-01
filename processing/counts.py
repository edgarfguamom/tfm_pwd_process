from collections import Counter, defaultdict


def stream_counts(strings, n, bos_eos=True):
    ctx_counts = defaultdict(Counter)
    for s in strings:
        seq = ("^" * (n - 1) + s + "$") if bos_eos else s
        for i in range(n - 1, len(seq)):
            ctx = seq[i - n + 1 : i]
            ch = seq[i]
            ctx_counts[ctx][ch] += 1
    return ctx_counts
