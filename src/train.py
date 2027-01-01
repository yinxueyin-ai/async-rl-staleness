"""GRPO on the running-sum task, with slime's loss, under several ways of being asynchronous.

mode
  sync      every batch comes from the current weights
  async     event simulation: K groups always in flight, one token per tick, weights swapped mid-response;
            a batch is the first B groups to finish (slime's fully async worker)
  coupled   replay: each group is sampled from the snapshot `lag` updates ago, lag drawn for its own length
  shuffled  same lags as `coupled`, permuted across the groups of the batch: staleness no longer follows length
  reversed  lag drawn for the mirrored length: short groups are the stale ones
"""
import argparse
import json
import os
import random
from collections import deque

import torch

import slime_bridge
from engine import Engine, generate
from model import PAD, VOCAB, forward, init_params
from task import LEVELS, L, P, POS, causal, gold, prompts, reward, sequence

LV = torch.tensor(LEVELS)


def pretrain(seed, target, path):
    """Supervised warm-up, stopped as soon as sampled accuracy is at least `target` at every length."""
    if os.path.exists(path):
        return torch.load(path)
    p = {k: v.requires_grad_() for k, v in init_params(seed).items()}
    opt = torch.optim.Adam(p.values(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    for i in range(3000):
        for h in opt.param_groups:
            h["lr"] = 2e-3 * min(1, (i + 1) / 50)
        n = LV[torch.randint(0, 4, (64,), generator=g)]
        d = prompts(n, g)
        r = gold(d, n)
        tok = sequence(d, r)[:, None]
        out = forward(p, tok, POS.expand_as(tok), causal(tok))[:, 0, P - 1 : L - 1]
        loss = torch.nn.functional.cross_entropy(out.reshape(-1, VOCAB), r.reshape(-1), ignore_index=PAD)
        opt.zero_grad(); loss.backward(); opt.step()
        if loss < 0.6 and i % 5 == 4 and min(evaluate(p, seed, 16, 8)) >= target:
            break
    p = {k: v.detach() for k, v in p.items()}
    torch.save(p, path)
    return p


@torch.no_grad()
def evaluate(p, seed, per_level=32, S=16):
    """Sampled accuracy at temperature 1, on the same prompts every time."""
    g = torch.Generator().manual_seed(10_000 + seed)
    b = generate(p, LV.repeat_interleave(per_level), S, g)
    r = reward(b["resp"], b["len"], b["d"][:, None].expand(-1, S, -1), b["n"][:, None].expand(-1, S))
    return r.view(4, -1).mean(1).tolist()


class Replay:
    def __init__(self, a, gen):
        self.a, self.gen, self.rng = a, gen, random.Random(a.seed)
        self.lags = None
        if a.mode != "sync":
            pool = json.load(open(a.lags))
            self.lags = {n: pool[str(n)] for n in LEVELS}
        self.keep = 1 + (max(map(max, self.lags.values())) if self.lags else 0)
        self.hist = deque(maxlen=self.keep)

    def next(self, p, version):
        a = self.a
        self.hist.append({k: v.detach().clone() for k, v in p.items()})
        n = LV[torch.randint(0, 4, (a.B,), generator=self.gen)]
        lag = [0] * a.B
        if self.lags:
            key = (lambda x: LEVELS[3 - LEVELS.index(x)]) if a.mode == "reversed" else (lambda x: x)
            lag = [self.rng.choice(self.lags[key(int(x))]) for x in n]
            if a.mode == "shuffled":
                self.rng.shuffle(lag)
        lag = [min(x, len(self.hist) - 1) for x in lag]
        stacked = {k: torch.stack([self.hist[-1 - x][k] for x in lag]) for k in p}
        b = generate(stacked, n, a.S, self.gen)
        b["lag"] = torch.tensor(lag)
        return b


class Async:
    def __init__(self, a, gen):
        self.a, self.gen = a, gen
        self.e, self.ready, self.dropped, self.ticks = Engine(a.K, a.S, gen), deque(), 0, 0
        self.fresh = True

    @torch.no_grad()
    def next(self, p, version):
        a, e, out = self.a, self.e, []
        p = {k: v.detach() for k, v in p.items()}
        while True:
            free = e.done.all(1).nonzero()[:, 0]
            if len(free):
                if not self.fresh:
                    b = e.take(free)
                    self.ready.extend({k: v[i] for k, v in b.items()} for i in range(len(free)))
                self.fresh = False
                e.admit(free, LV[torch.randint(0, 4, (len(free),), generator=self.gen)], version, p)
            while self.ready and len(out) < a.B:
                x = self.ready.popleft()
                if a.max_lag is not None and version - int(x["first"]) > a.max_lag:
                    self.dropped += 1
                    continue
                out.append(x)
            if len(out) == a.B:
                break
            e.tick(p)
            self.ticks += 1
        b = {k: torch.stack([x[k] for x in out]) for k in out[0]}
        b["lag"] = version - b["first"]
        return b


def step(p, opt, b, a, loss_mod, args):
    K, S = b["len"].shape
    d = b["d"][:, None].expand(-1, S, -1)
    n = b["n"][:, None].expand(-1, S)
    rew = reward(b["resp"], b["len"], d, n)
    adv = rew - rew.mean(1, keepdim=True)
    adv = adv / (rew.std(1, keepdim=True) + 1e-6)  # slime/data/batch_builder.py, --grpo-std-normalization
    tok = sequence(d, b["resp"])
    logits = forward(p, tok, POS.expand_as(tok), causal(tok))
    flat, keep = tok.flatten(0, 1), (tok != PAD).flatten(0, 1)
    rl = b["len"].flatten().tolist()
    tl = keep.sum(1).tolist()
    old = [x[:r] for x, r in zip(b["logp"].flatten(0, 1), rl)]
    batch = dict(
        total_lengths=tl, response_lengths=rl, unconcat_tokens=[x[m] for x, m in zip(flat, keep)],
        loss_masks=[torch.ones(r) for r in rl], rollout_mask_sums=[torch.tensor(r) for r in rl],
        rollout_log_probs=old, advantages=[torch.full((r,), v) for r, v in zip(rl, adv.flatten().tolist())],
    )
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean

    reducer = get_sum_of_sample_mean(tl, rl, batch["loss_masks"], batch["rollout_mask_sums"])
    loss, _ = loss_mod.policy_loss_function(args, batch, logits.flatten(0, 1)[keep][None], reducer)
    opt.zero_grad()
    (loss / (K * S)).backward()
    torch.nn.utils.clip_grad_norm_(p.values(), 1.0)
    opt.step()
    with torch.no_grad():  # diagnostics only
        lp = logits[:, :, P - 1 : L - 1].log_softmax(-1).gather(-1, b["resp"].clamp_max(VOCAB - 1)[..., None])[..., 0]
        m = b["resp"] != PAD
        ratio = (lp - b["logp"]).exp()
        outside = ((ratio > 2) | (ratio < 0.5)) & m
        drift = (lp - b["logp"]).abs() * m
        return [
            dict(n=int(b["n"][k]), lag=int(b["lag"][k]), rew=rew[k].mean().item(), len=b["len"][k].float().mean().item(),
                 drift=(drift[k].sum() / m[k].sum()).item(), outside=(outside[k].sum() / m[k].sum()).item())
            for k in range(K)
        ]


def run(a):
    torch.set_num_threads(1)
    os.makedirs(a.cache, exist_ok=True)
    p0 = pretrain(a.seed, a.sft, f"{a.cache}/sft{a.sft}_s{a.seed}.pt")
    p = {k: v.clone().requires_grad_() for k, v in p0.items()}
    opt = torch.optim.Adam(p.values(), lr=a.lr, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(1000 + a.seed)
    src = Async(a, gen) if a.mode == "async" else Replay(a, gen)
    loss_mod, args = slime_bridge.load_loss(), slime_bridge.loss_args(a.correction)
    res = dict(config=vars(a), steps=[0], acc=[evaluate(p, a.seed)], ticks=[0], log=[])
    for t in range(a.steps):
        rows = step(p, opt, src.next(p, t), a, loss_mod, args)
        for r in rows:
            r["t"] = t
        res["log"] += rows
        if (t + 1) % a.eval_every == 0:
            res["steps"].append(t + 1)
            res["acc"].append(evaluate(p, a.seed))
            res["ticks"].append(getattr(src, "ticks", 0))
    res["dropped"] = getattr(src, "dropped", 0)
    if a.out:
        json.dump(res, open(a.out, "w"))
    return res


def parser():
    q = argparse.ArgumentParser()
    q.add_argument("--mode", default="sync", choices=["sync", "async", "coupled", "shuffled", "reversed"])
    q.add_argument("--correction", default="none", choices=list(slime_bridge.CORRECTIONS))
    q.add_argument("--B", type=int, default=16)
    q.add_argument("--S", type=int, default=8)
    q.add_argument("--K", type=int, default=64)
    q.add_argument("--max-lag", type=int)
    q.add_argument("--lags")
    q.add_argument("--lr", type=float, default=1e-3)
    q.add_argument("--sft", type=float, default=0.3)
    q.add_argument("--steps", type=int, default=400)
    q.add_argument("--eval-every", type=int, default=25)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--cache", default="cache")
    q.add_argument("--out")
    return q


if __name__ == "__main__":
    r = run(parser().parse_args())
    for s, x in zip(r["steps"], r["acc"]):
        print(s, [round(v, 3) for v in x])
