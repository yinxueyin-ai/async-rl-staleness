"""Summarise results/: per-length tables, paired contrasts and figures.

Measure, fixed before the full grid was run: accuracy averaged over the evaluations at steps 25..200.
Every condition with the same seed starts from the same warm-up weights, so contrasts are paired by seed.
"""
import collections
import glob
import gzip
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEVELS = (4, 8, 16, 32)
T95 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}


def load():
    """Raw runs (results/*.json, ~400 KB each) when present, otherwise the committed compact copy."""
    d = collections.defaultdict(dict)
    for f in sorted(glob.glob(f"{ROOT}/results/*.json")):
        cond, seed = os.path.basename(f)[:-5].rsplit("_s", 1)
        r = json.load(open(f))
        warm = [x for x in r.pop("log") if x["t"] >= 36]  # after the cold start at K = 192
        by = {n: [x for x in warm if x["n"] == n] for n in LEVELS}
        r["groups"] = {n: len(v) for n, v in by.items()}
        for k in ("lag", "drift", "outside"):
            r[k] = {n: float(np.mean([x[k] for x in v])) if v else None for n, v in by.items()}
        r["mean_lag"] = float(np.mean([x["lag"] for x in warm]))
        r["config"] = {k: v for k, v in r["config"].items() if k not in ("out", "cache", "lags")}
        d[cond][int(seed)] = r
    compact = f"{ROOT}/results/runs.json.gz"
    if d:
        with gzip.GzipFile(compact, "wb", mtime=0) as f:
            f.write(json.dumps(d).encode())
    else:
        d = {c: {int(s): r for s, r in v.items()} for c, v in json.load(gzip.open(compact)).items()}
    return d


def key(mode, K=192, lr=5e-4, corr="none", x=None, pool=""):
    return f"{mode}_K{0 if mode == 'sync' else K}_lr{lr}_{corr}_x{x}{pool}"


def auc(r):
    return np.array(r["acc"])[1:].mean(0)


def ci(x):
    x = np.asarray(x)
    return x.mean(0), T95[len(x) - 1] * x.std(0, ddof=1) / math.sqrt(len(x))


def contrast(d, a, b):
    """a minus b, paired by seed, in accuracy points."""
    s = sorted(set(d[a]) & set(d[b]))
    x = np.array([auc(d[a][i]) - auc(d[b][i]) for i in s]) * 100
    m, h = ci(x)
    return m, h, (x > 0).sum(0), len(s)


def main():
    d = load()
    lines = ["| condition | n | " + " | ".join(f"len {n}" for n in LEVELS) + " | mean lag | dropped |", "|---|---|" + "---|" * 6]
    for c in sorted(d):
        m, h = ci([auc(r) * 100 for r in d[c].values()])
        lag = np.mean([r["mean_lag"] for r in d[c].values()])
        got = sum(r["config"]["steps"] * r["config"]["B"] for r in d[c].values())
        drop = sum(r["dropped"] for r in d[c].values())
        lines.append(f"| {c} | {len(d[c])} | " + " | ".join(f"{a:.1f} ± {b:.1f}" for a, b in zip(m, h)) + f" | {lag:.1f} | {drop / (got + drop):.0%} |")
    lines += ["", "| contrast (points, 95% CI, seeds > 0) | " + " | ".join(f"len {n}" for n in LEVELS) + " |", "|---|" + "---|" * 4]
    N = key("async")
    pairs = [("async K192 - sync", N, key("sync")), ("async K64 - sync", key("async", 64), key("sync"))]
    for K in (64, 192):
        pairs += [(f"coupled - shuffled, K{K}", key("coupled", K), key("shuffled", K)), (f"reversed - shuffled, K{K}", key("reversed", K), key("shuffled", K))]
    pairs += [(f"coupled - shuffled, lr {lr}", key("coupled", lr=lr), key("shuffled", lr=lr)) for lr in (3e-4, 1e-3)]
    for c in ("ppo", "tis", "icepop"):
        pairs += [(f"async {c} - async none", key("async", corr=c), N), (f"async {c} - sync", key("async", corr=c), key("sync")),
                  (f"coupled - shuffled, {c}", key("coupled", corr=c), key("shuffled", corr=c))]
    pairs += [(f"drop lag>{x} - async", key("async", x=x), N) for x in (8, 16)]
    T = key("async", corr="tis")
    pairs += [(f"tis: drop lag>{x} - keep all", key("async", corr="tis", x=x), T) for x in (8, 16)]
    pairs += [("coupled (oldest-token lag) - async", key("coupled"), N), ("coupled (half that lag) - async", key("coupled", pool="_K192half"), N)]
    for name, a, b in pairs:
        if a in d and b in d:
            m, h, pos, n = contrast(d, a, b)
            lines.append(f"| {name} | " + " | ".join(f"{x:+.1f} ± {y:.1f} ({p}/{n})" for x, y, p in zip(m, h, pos)) + " |")
    lines += ["", "| groups trained on after step 36, share by length | " + " | ".join(f"len {n}" for n in LEVELS) + " |", "|---|" + "---|" * 4]
    for c in (key("sync"), N, key("async", x=16), key("async", x=8)):
        if c in d:
            g = np.sum([[r["groups"][n if n in r["groups"] else str(n)] for n in LEVELS] for r in d[c].values()], 0)
            lines.append(f"| {c} | " + " | ".join(f"{v:.0%}" for v in g / g.sum()) + " |")
    lines += ["", "| error rate relative to sync (geometric mean over seeds) | " + " | ".join(f"len {n}" for n in LEVELS) + " |", "|---|" + "---|" * 4]
    for c in (key("async", 64), N, key("async", corr="tis"), key("async", x=8)):
        if c in d:
            s = sorted(set(d[c]) & set(d[key("sync")]))
            r = np.exp(np.mean([np.log((1 - auc(d[c][i])) / (1 - auc(d[key("sync")][i]))) for i in s], 0))
            lines.append(f"| {c} | " + " | ".join(f"{v:.1f}x" for v in r) + " |")
    open(f"{ROOT}/results/summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return d


if __name__ == "__main__":
    main()
