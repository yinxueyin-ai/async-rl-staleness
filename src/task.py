"""Running-sum task. Prompt: n digits and '='. Response: the n running sums mod 10, then EOS.

Only the last running sum is rewarded. n sets both how long the response is and how hard it is.
"""
import torch

from model import EOS, EQ, MAXN, PAD

LEVELS = (4, 8, 16, 32)
P = MAXN + 1  # response starts here; prompts are right-padded before it and masked
L = P + MAXN + 1
POS = torch.cat([torch.arange(MAXN + 1), MAXN + 2 + torch.arange(MAXN + 1)])


def prompts(n, g):
    """n: [K] -> digits [K, MAXN], padded."""
    d = torch.randint(0, 10, (len(n), MAXN), generator=g)
    d[torch.arange(MAXN)[None] >= n[:, None]] = PAD
    return d


def gold(d, n):
    c = torch.where(d == PAD, 0, d).cumsum(-1) % 10
    out = torch.full((len(n), MAXN + 1), PAD)
    idx = torch.arange(MAXN + 1)[None]
    out[:, :MAXN] = c
    out[idx == n[:, None]] = EOS
    out[idx > n[:, None]] = PAD
    return out


def sequence(d, r):
    """digits + '=' + response: tokens [.., L]."""
    eq = torch.full((*d.shape[:-1], 1), EQ)
    return torch.cat([d, eq, r], -1)


def causal(tok):
    """[.., T] tokens -> [.., T, T] mask that hides PAD keys."""
    T = tok.shape[-1]
    m = torch.ones(T, T, dtype=torch.bool).tril() & (tok != PAD)[..., None, :]
    return m | torch.eye(T, dtype=torch.bool)


def reward(r, length, d, n):
    """1 when the response ends with EOS and the token before it is the full sum."""
    total = torch.where(d == PAD, 0, d).sum(-1) % 10
    last = r.gather(-1, (length - 1)[..., None])[..., 0]
    ans = r.gather(-1, (length - 2).clamp_min(0)[..., None])[..., 0]
    return ((last == EOS) & (length >= 2) & (ans == total)).float()
