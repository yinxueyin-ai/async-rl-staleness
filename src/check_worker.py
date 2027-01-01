"""Drive slime's real AsyncRolloutWorker with a stub engine and compare the staleness slime reports
with the staleness its docs define (current version minus the version of the oldest token).

Real: the worker, its group scheduling, Sample bookkeeping, slime's staleness metric, and SGLang's
functions that build `weight_version` / `weight_versions` in meta_info.
Stubbed: the GPU engine. A response of n tokens takes n ticks; the clock advances one tick at a time.
"""
import asyncio
import importlib.util
import json
import os
import random
import sys
import types
from types import SimpleNamespace

import slime_bridge

SGLANG = os.environ.get("SGLANG_PATH", os.path.expanduser("~/w/sgl/v0521"))
LEVELS = (4, 8, 16, 32)


def sglang_versions():
    """Load sglang/srt/utils/weight_versions.py alone; its only sglang import is a pydantic helper."""
    for n in ("sglang", "sglang.srt", "sglang.srt.utils"):
        sys.modules.setdefault(n, types.ModuleType(n))
    helper = types.ModuleType("sglang.srt.utils.msgspec_utils")
    helper.msgspec_struct_pydantic_core_schema = lambda *a: None
    sys.modules[helper.__name__] = helper
    spec = importlib.util.spec_from_file_location("wv", f"{SGLANG}/python/sglang/srt/utils/weight_versions.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["wv"] = m
    spec.loader.exec_module(m)
    return m


async def simulate(groups_in_flight=192, B=16, S=2, steps=60, seed=0):
    fa, wv = slime_bridge.load_worker(), sglang_versions()
    from slime.utils.staleness import sample_staleness
    from slime.utils.types import Sample

    rng = random.Random(seed)
    clock = SimpleNamespace(version=0, live={})
    fa.GenerateState = lambda args: SimpleNamespace(sampling_params={})

    async def generate(args, group, sampling_params, evaluation=False):
        async def one(s):
            n = s.metadata["n"]
            req = SimpleNamespace(output_ids=[], weight_version_events=[], need=n, done=asyncio.Event())
            s.metadata["first"] = None
            clock.live[id(req)] = (req, s)
            await req.done.wait()
            spans = wv.compute_weight_version_spans(req.weight_version_events, str(clock.version), n)
            meta = {"finish_reason": {"type": "stop"}, "completion_tokens": n}
            wv.add_weight_versions_to_meta_info(meta, spans, n)
            s.append_response_tokens(SimpleNamespace(), tokens=req.output_ids, log_probs=[0.0] * n, meta_info=meta)
            s.metadata["spans"] = meta["weight_versions"]
            return s

        return list(await asyncio.gather(*(one(s) for s in group)))

    fa.generate_and_rm_group = generate

    class Data:
        def get_samples(self, _):
            n = rng.choice(LEVELS)
            return [[Sample(prompt="p", metadata={"n": n}) for _ in range(S)]]

        def add_samples(self, groups):
            raise AssertionError("nothing should be aborted")

    args = SimpleNamespace(n_samples_per_prompt=S)
    w = fa.AsyncRolloutWorker(args, Data(), concurrency=groups_in_flight * S)
    w.poll_interval = 0
    loop = asyncio.create_task(w._loop())
    rows = []
    while clock.version < steps:
        for _ in range(4):  # let the worker reap finished groups and admit new ones
            await asyncio.sleep(0)
        while w.queue_size() >= B and clock.version < steps:
            for _, group in w.get_completed_groups(limit=B):
                for s in group:
                    rows.append(dict(t=clock.version, n=s.metadata["n"], reported=sample_staleness(s, clock.version),
                                     true=clock.version - int(s.metadata["spans"][0]["version"])))
            # in-place weight update (--flush-cache-interval 0): unfinished requests record the old version
            wv.record_weight_version_events([r for r, _ in clock.live.values()], str(clock.version))
            clock.version += 1
        for key, (r, s) in list(clock.live.items()):
            r.output_ids.append(1)
            if len(r.output_ids) == r.need:
                r.done.set()
                del clock.live[key]
    w.running = False
    loop.cancel()
    return [r for r in rows if r["t"] >= 36]


if __name__ == "__main__":
    out = {}
    for K in (64, 192):
        rows = asyncio.run(simulate(K))
        out[K] = {}
        for n in LEVELS:
            v = [r for r in rows if r["n"] == n]
            out[K][n] = dict(samples=len(v), reported=sum(r["reported"] for r in v) / len(v), true=sum(r["true"] for r in v) / len(v))
            print(K, n, {k: round(x, 2) for k, x in out[K][n].items()})
        out[K]["all"] = dict(reported=sum(r["reported"] for r in rows) / len(rows), true=sum(r["true"] for r in rows) / len(rows))
        print(K, "all", {k: round(x, 2) for k, x in out[K]["all"].items()})
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)
