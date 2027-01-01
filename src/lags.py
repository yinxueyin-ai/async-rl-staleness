"""Turn the staleness observed in an `async` run into the per-length pools used by the replay modes."""
import json
import sys

from task import LEVELS

r = json.load(open(sys.argv[1]))
skip = 3 * r["config"]["K"] // r["config"]["B"]  # drop the cold start
pool = {n: [x["lag"] for x in r["log"] if x["n"] == n and x["t"] >= skip] for n in LEVELS}
json.dump(pool, open(sys.argv[2], "w"))
for n in LEVELS:
    v = sorted(pool[n])
    print(n, "groups", len(v), "mean lag", round(sum(v) / len(v), 2), "p5-p95", v[len(v) // 20], v[-len(v) // 20])
