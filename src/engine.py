"""Sampling. `Engine` decodes one token per tick for every in-flight group, like continuous batching."""
import torch

from model import D, EOS, EQ, H, LAYERS, MAXN, PAD, forward
from task import L, P, POS, prompts


class Engine:
    """K group slots of S samples. Weights may be swapped between ticks; unfinished KV is kept
    (slime: --flush-cache-interval 0)."""

    def __init__(self, K, S, gen):
        self.K, self.S, self.gen = K, S, gen
        self.cache = [(torch.zeros(K, S, L, H, D // H), torch.zeros(K, S, L, H, D // H)) for _ in range(LAYERS)]
        self.d = torch.full((K, MAXN), PAD)
        self.n = torch.zeros(K, dtype=torch.long)
        self.resp = torch.full((K, S, MAXN + 1), PAD)
        self.logp = torch.zeros(K, S, MAXN + 1)
        self.len = torch.zeros(K, S, dtype=torch.long)
        self.done = torch.ones(K, S, dtype=torch.bool)
        self.first = torch.zeros(K, dtype=torch.long)  # version that generated the group's first token

    def admit(self, slots, n, version, params=None):
        """Place prompts. The '=' token is fed by the next tick, so prefill covers the digits only."""
        d = prompts(n, self.gen)
        self.d[slots], self.n[slots], self.first[slots] = d, n, version
        self.resp[slots], self.logp[slots], self.len[slots], self.done[slots] = PAD, 0.0, 0, False
        tok = d[:, None]
        m = (torch.ones(MAXN, MAXN, dtype=torch.bool).tril() & (tok != PAD)[..., None, :]) | torch.eye(MAXN, dtype=torch.bool)
        kv = []
        forward(params, tok, POS[:MAXN].expand_as(tok), m, collect=kv)
        for (ck, cv), (k, v) in zip(self.cache, kv):
            ck[slots, :, :MAXN], cv[slots, :, :MAXN] = k.expand(-1, self.S, -1, -1, -1), v.expand(-1, self.S, -1, -1, -1)

    def tick(self, params, greedy=False):
        i = self.len.clamp_max(MAXN)
        prev = torch.where(i == 0, EQ, self.resp.gather(-1, (i - 1).clamp_min(0)[..., None])[..., 0])
        at = MAXN + i
        key_ok = torch.cat(
            [(self.d != PAD)[:, None].expand(-1, self.S, -1), torch.arange(MAXN + 2)[None, None] <= i[..., None]], -1
        )
        logits = forward(params, prev[..., None], POS[at][..., None], key_ok[:, :, None], self.cache, at)[:, :, 0]
        lp = logits.log_softmax(-1)
        t = lp.argmax(-1) if greedy else torch.multinomial(lp.exp().flatten(0, 1), 1, generator=self.gen).view(self.K, self.S)
        live = ~self.done
        k, s = live.nonzero(as_tuple=True)
        j = i[k, s]
        self.resp[k, s, j], self.logp[k, s, j] = t[k, s], lp[k, s, t[k, s]]
        self.len[k, s] += 1
        self.done[k, s] = (t[k, s] == EOS) | (self.len[k, s] > MAXN)

    def keep(self, m):
        self.cache = [(k[m], v[m]) for k, v in self.cache]
        for name in ("d", "n", "resp", "logp", "len", "done", "first"):
            setattr(self, name, getattr(self, name)[m])
        self.K = len(self.n)

    def take(self, k):
        return dict(d=self.d[k].clone(), n=self.n[k].clone(), resp=self.resp[k].clone(), logp=self.logp[k].clone(),
                    len=self.len[k].clone(), first=self.first[k].clone())


@torch.no_grad()
def generate(params, n, S, gen, greedy=False):
    """One group per entry of n, each finished under fixed weights (shared, or stacked per group)."""
    K = len(n)
    e = Engine(K, S, gen)
    e.admit(torch.arange(K), n, 0, params)
    many, ids, parts = params["tok"].dim() == 3, torch.arange(K), []
    while True:
        over = e.done.all(1)
        if over.all() or over.sum() * 4 >= len(over):  # drop finished groups from the working set
            parts.append((ids[over], e.take(over)))
            if over.all():
                break
            ids = ids[~over]
            e.keep(~over)
            params = {k: v[~over] for k, v in params.items()} if many else params
        e.tick(params, greedy)
    order = torch.cat([i for i, _ in parts]).argsort()
    return {k: torch.cat([x[k] for _, x in parts])[order] for k in parts[0][1]}
