"""Run a grid of train.py configs on all cores; finished runs are skipped."""
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SEEDS = range(8)


def cfg(mode, K=192, lr=5e-4, corr="none", max_lag=None, steps=200, pool=None):
    return dict(mode=mode, K=K, lr=lr, correction=corr, max_lag=max_lag, steps=steps, pool=pool)


GRIDS = {
    # does it matter WHO is stale? same lags, different assignment
    "assign": [cfg("sync")] + [cfg(m, K) for K in (64, 192) for m in ("async", "coupled", "shuffled", "reversed")],
    # do slime's corrections change the answer? (with fresh data all four give the same gradient, so no sync runs)
    "correct": [cfg(m, corr=c) for c in ("ppo", "tis", "icepop") for m in ("async", "coupled", "shuffled")],
    # discard groups older than a threshold
    "drop": [cfg("async", max_lag=x) for x in (8, 16)],
    "lr": [cfg(m, lr=lr) for lr in (3e-4, 1e-3) for m in ("sync", "coupled", "shuffled")],
    # a response written across updates has tokens of every age; is its oldest token the right measure?
    "droptis": [cfg("async", corr="tis", max_lag=x) for x in (8, 16)],
    "half": [cfg("coupled", pool="K192half")],
}


def name(c, s):
    return f"{c['mode']}_K{c['K'] if c['mode'] != 'sync' else 0}_lr{c['lr']}_{c['correction']}_x{c['max_lag']}{'_' + c['pool'] if c.get('pool') else ''}_s{s}"


def go(job):
    c, s = job
    out = f"{ROOT}/results/{name(c, s)}.json"
    if os.path.exists(out):
        return
    cmd = [sys.executable, f"{HERE}/train.py", "--cache", f"{ROOT}/cache", "--seed", str(s), "--out", out]
    for k, v in c.items():
        if v is not None and k != "pool":
            cmd += [f"--{k.replace('_', '-')}", str(v)]
    if c["mode"] in ("coupled", "shuffled", "reversed"):
        cmd += ["--lags", f"{ROOT}/lags/{c['pool'] or 'K' + str(c['K'])}.json"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(name(c, s), r.stderr[-800:], flush=True)


if __name__ == "__main__":
    seeds = range(int(sys.argv[2])) if len(sys.argv) > 2 else SEEDS
    jobs = [(c, s) for s in seeds for g in sys.argv[1].split(",") for c in GRIDS[g]]
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        list(ex.map(go, jobs))
