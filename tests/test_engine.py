import torch

import slime_bridge
from engine import Engine, generate
from model import PAD, VOCAB, forward, init_params
from task import LEVELS, L, P, POS, causal, gold, prompts, reward, sequence
from train import Async, Replay, parser


def full_logp(p, b):
    S = b["len"].shape[1]
    tok = sequence(b["d"][:, None].expand(-1, S, -1), b["resp"])
    lp = forward(p, tok, POS.expand_as(tok), causal(tok))[:, :, P - 1 : L - 1].log_softmax(-1)
    return lp.gather(-1, b["resp"][..., None])[..., 0] * (b["resp"] != PAD)


def test_cached_decoding_matches_full_forward():
    p, g = init_params(0), torch.Generator().manual_seed(0)
    b = generate(p, torch.tensor([4, 32, 8, 16]), 5, g)
    torch.testing.assert_close(full_logp(p, b), b["logp"], atol=1e-4, rtol=1e-4)


def test_each_group_uses_its_own_policy():
    ps, g = [init_params(i) for i in range(3)], torch.Generator().manual_seed(0)
    b = generate({k: torch.stack([p[k] for p in ps]) for k in ps[0]}, torch.tensor([4, 8, 32]), 5, g)
    for i, p in enumerate(ps):
        one = {k: v[i : i + 1] for k, v in b.items()}
        torch.testing.assert_close(full_logp(p, one), one["logp"], atol=1e-4, rtol=1e-4)


def test_reward_accepts_gold_only():
    g = torch.Generator().manual_seed(0)
    n = torch.tensor(LEVELS)
    d = prompts(n, g)
    r = gold(d, n)
    assert reward(r, n + 1, d, n).tolist() == [1, 1, 1, 1]
    wrong = r.clone()
    wrong[torch.arange(4), n - 1] = (wrong[torch.arange(4), n - 1] + 1) % 10
    assert reward(wrong, n + 1, d, n).sum() == 0


def test_shuffling_keeps_the_lags_of_the_batch(tmp_path):
    import json

    f = tmp_path / "lags.json"
    f.write_text(json.dumps({n: [i + 1] for i, n in enumerate(LEVELS)}))
    got = {}
    for mode in ("coupled", "shuffled"):
        a = parser().parse_args(["--mode", mode, "--lags", str(f), "--B", "64", "--S", "2"])
        src = Replay(a, torch.Generator().manual_seed(0))
        for t in range(6):
            got[mode] = src.next(init_params(t), t)
    c, s = got["coupled"], got["shuffled"]
    assert (c["lag"] == torch.log2(c["n"].float()).long() - 1).all()

    assert (s["lag"] != torch.log2(s["n"].float()).long() - 1).any()


def test_async_first_version_and_drop():
    a = parser().parse_args(["--mode", "async", "--K", "32", "--B", "4", "--S", "2", "--max-lag", "3"])
    src = Async(a, torch.Generator().manual_seed(0))
    for t in range(30):
        b = src.next(init_params(0), t)
        assert int(b["lag"].max()) <= 3 and int(b["lag"].min()) >= 0
    assert src.dropped > 0


def test_slime_loss_gradient_is_policy_gradient_when_fresh():
    loss_mod = slime_bridge.load_loss()
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean

    torch.manual_seed(0)
    tl, rl = [6, 9], [3, 5]
    toks = [torch.randint(0, VOCAB, (t,)) for t in tl]
    grads = []
    for corr in ("none", "ppo", "tis", "icepop"):
        logits = torch.randn(1, 15, VOCAB, generator=torch.Generator().manual_seed(1)).requires_grad_()
        lp = logits[0].log_softmax(-1)
        per = [lp[s + t - r - 1 : s + t - 1].gather(-1, x[-r:, None])[:, 0] for s, t, r, x in zip([0, 6], tl, rl, toks)]
        adv = [1.0, -0.5]
        batch = dict(total_lengths=tl, response_lengths=rl, unconcat_tokens=toks, loss_masks=[torch.ones(r) for r in rl],
                     rollout_mask_sums=[torch.tensor(r) for r in rl], rollout_log_probs=[x.detach() for x in per],
                     advantages=[torch.full((r,), v) for r, v in zip(rl, adv)])
        red = get_sum_of_sample_mean(tl, rl, batch["loss_masks"], batch["rollout_mask_sums"])
        loss, _ = loss_mod.policy_loss_function(slime_bridge.loss_args(corr), batch, logits, red)
        g = torch.autograd.grad(loss, logits, retain_graph=True)[0]
        ref = torch.autograd.grad(-sum(v * x.mean() for v, x in zip(adv, per)), logits)[0]
        torch.testing.assert_close(g, ref, atol=1e-5, rtol=1e-4)
