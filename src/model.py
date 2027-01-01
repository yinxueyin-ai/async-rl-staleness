"""Tiny transformer whose weights may differ per group, so one call can sample from many policy versions."""
import torch
import torch.nn.functional as F

D, H, LAYERS, VOCAB, MAXN = 48, 4, 2, 13, 32
EQ, EOS, PAD = 10, 11, 12


def init_params(seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, std=0.02: torch.randn(*s, generator=g) * std
    p = {"tok": r(VOCAB, D, std=0.1), "pos": r(2 * (MAXN + 2), D, std=0.1), "out": r(D, VOCAB)}
    for l in range(LAYERS):
        p |= {f"qkv{l}": r(D, 3 * D, std=D**-0.5), f"proj{l}": r(D, D), f"up{l}": r(D, 4 * D, std=D**-0.5), f"down{l}": r(4 * D, D)}
        p |= {f"n1{l}": torch.ones(D), f"n2{l}": torch.ones(D)}
    p["nf"] = torch.ones(D)
    return p


def norm(x, g):
    return x * g * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def forward(p, tok, pos, mask, cache=None, at=None, collect=None):
    """tok, pos: [K, S, T]. Each weight is [..] (shared) or [K, ..] (one policy per group).

    mask: bool [K, S, T, L] over key positions. With `cache`, T is 1 and `at` [K, S] is the slot written.
    `collect` receives the keys and values of every layer (used for prefill).
    """
    K, S, T = tok.shape
    many = p["tok"].dim() == 3
    lin = (lambda x, w: torch.bmm(x.reshape(K, S * T, -1), w).view(K, S, T, -1)) if many else (lambda x, w: x @ w)
    gain = (lambda w: w[:, None, None]) if many else (lambda w: w)
    if many:
        k = torch.arange(K)[:, None, None]
        x = p["tok"][k, tok] + p["pos"][k, pos]
    else:
        x = p["tok"][tok] + p["pos"][pos]
    for l in range(LAYERS):
        q, key, v = lin(norm(x, gain(p[f"n1{l}"])), p[f"qkv{l}"]).view(K, S, T, 3, H, D // H).unbind(3)
        if collect is not None:
            collect.append((key, v))
        if cache is not None:
            ck, cv = cache[l]
            kk, ss = torch.meshgrid(torch.arange(K), torch.arange(S), indexing="ij")
            ck[kk, ss, at], cv[kk, ss, at] = key[:, :, 0], v[:, :, 0]
            key, v = ck, cv
        if cache is not None:  # one query per sequence: plain matmul beats the SDPA kernel on CPU
            w = (key.view(K * S, -1, H, D // H).permute(0, 2, 1, 3) @ q.view(K * S, H, D // H, 1))[..., 0]
            w = w.mul((D // H) ** -0.5).masked_fill(~mask.view(K * S, 1, -1), float("-inf")).softmax(-1)
            a = (w[:, :, None] @ v.view(K * S, -1, H, D // H).permute(0, 2, 1, 3))[:, :, 0]
        else:
            a = F.scaled_dot_product_attention(
                q.flatten(0, 1).transpose(1, 2), key.flatten(0, 1).transpose(1, 2), v.flatten(0, 1).transpose(1, 2),
                attn_mask=mask.flatten(0, 1)[:, None],
            )
            a = a.transpose(1, 2)
        x = x + lin(a.reshape(K, S, T, D), p[f"proj{l}"])
        x = x + lin(F.gelu(lin(norm(x, gain(p[f"n2{l}"])), p[f"up{l}"])), p[f"down{l}"])
    out = lin(norm(x, gain(p["nf"])), p["out"])
    return torch.cat([out[..., :PAD], torch.full_like(out[..., PAD:], -1e4)], -1)  # PAD is never sampled
