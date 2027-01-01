# Who pays for asynchronous RL?

Fully asynchronous RL (as in [slime](https://github.com/THUDM/slime)) never waits for slow rollouts, so a
response that takes longer to write is trained on by a newer policy than the one that wrote it. **Long
responses are always the stale ones, and long problems are often the hard ones.** This repository asks what
that coupling costs, using slime's own loss and async worker on a CPU.

## Findings

All numbers come from a tiny transformer on a synthetic task (see [Limits](#limits)).

**1. Discarding stale samples means discarding long problems.** With a 16-update limit, 24% of finished groups
are thrown away and 32-token problems fall from 25% of the training data to 1%. Against keeping everything
(both with TIS, slime's truncated importance sampling), accuracy moves by +0.2 and +0.7 points on the two
shortest lengths and by **-20.0 ± 5.4 points on the longest, in 8 of 8 seeds**. Average staleness halves,
so the dashboard looks better while the hard problems barely improve: they go from 44% to 57% by the end of
training, against 87% when everything is kept.

![Effect of discarding stale samples](figures/drop.png)

**2. Correct instead of discard, or keep fewer groups in flight.** On the longest problems, asynchrony with no
correction costs 24.1 ± 10.0 points against synchronous training. TIS cuts that to 7.5 ± 3.0. Keeping 64
groups in flight instead of 192 cuts it to 4.2 ± 1.4 with no correction at all.

**3. When corrected, long problems lose a little because *they* are the stale ones.** I replayed the same
staleness values, once attached to the long responses and once shuffled across the batch. The coupling costs
the longest problems 3.5 ± 3.4 points with TIS, 2.3 ± 1.9 with the PPO clip and 2.8 ± 2.1 with IcePop.
Without a correction the difference is too noisy to call (-4.6 ± 10.1). Making the *short* responses stale
instead was worse for every length in the uncorrected runs (-11 to -16 points), which I did not expect.

![Coupled against shuffled staleness](figures/who.png)

**4. slime's staleness metric misses most of this when weights are updated in place.** With
`--flush-cache-interval 0`, one request can span many weight versions. SGLang 0.5.21 returns all of them in
`weight_versions` and the *last* one in `weight_version`. slime (commit `d07f0eb`) reads only the last, while its
docs define staleness by the oldest token. Driving slime's real worker with a stub engine, 32-token responses
are 22.5 updates old by that definition and are recorded as 0.1. Staleness-based ordering reads the same field.
[`slime-staleness.patch`](slime-staleness.patch) fixes it, with a test.

![Recorded against actual staleness](figures/worker.png)

**5. The oldest token overstates the harm.** Sampling whole responses from a policy as old as the oldest token
costs 22.4 ± 10.0 points more than the real in-place process. Using half that age removes most of the gap
(-3.7 ± 7.7). The average token age looks like the better quantity to monitor.

Full tables with every condition: [`results/summary.md`](results/summary.md).

## Method

- **Task.** Given 4, 8, 16 or 32 digits, write the running sums mod 10; only the last one is rewarded. Length
  sets both how long a response takes and how hard it is.
- **Model.** Two-layer transformer, width 48, warmed up with supervised training until every length reaches
  about 30% accuracy. Then 200 GRPO steps of 16 prompts x 8 samples.
- **From slime, unmodified.** `policy_loss_function` with its PPO, TIS and IcePop paths, the reducer, and
  (for finding 4) `AsyncRolloutWorker`, `Sample` and the staleness metric. Only Megatron's process-group
  queries and the router package are stubbed, in [`src/slime_bridge.py`](src/slime_bridge.py).
- **Asynchrony.** Event simulation: a fixed number of groups is in flight, each tick writes one token for all of
  them, and every 16 finished groups trigger an update that swaps the weights mid-response.
- **Causal control.** Replay modes sample each group from a stored past policy. `coupled` draws its age from
  what was observed for its length; `shuffled` permutes the same ages inside the batch.
- **Statistics.** 8 seeds, paired by warm-up weights; means with 95% t intervals, not adjusted for multiple
  comparisons. The measure, accuracy averaged over steps 25 to 200, was fixed before the full grid. Two sets of
  runs were added after seeing early results: discarding with TIS, because plain async was too unstable a baseline,
  and the half-age replay.

## Limits

- This is a toy model and a toy task. It shows a mechanism, not the size of the effect in a real LLM.
- Length and difficulty are tied by construction. Problems that are long but easy were not tested.
- Point losses are largest on long problems partly because those have the most room to move. As a ratio of error
  rates, uncorrected asynchrony hurts all lengths (2.3x to 3.5x). Finding 1 does not depend on this: its sign flips.
- The comparison is per update. Training takes no simulated time, and the wall-clock gain from asynchrony is not measured.
- slime has no option to discard by staleness; a user would add it as a filter. Other systems do have one.
- No GPU run was made, and the patch has only been tested on CPU.

## Related work

[Applied Compute](https://www.appliedcompute.com/research/staleness-in-fully-async-rl) derived how staleness depends
on concurrency and showed that a staleness limit favours short rollouts; it lists the effect on reward as open.
[Asynchronous LLM Post-Training](https://arxiv.org/abs/2610.01896) notes that long responses are both staler and
more prone to extreme ratios. [Stable Asynchrony](https://arxiv.org/abs/2602.17616) links collapse to importance-weight
variance. What is added here is the accuracy cost by problem length, and the shuffled control that separates
"long samples are stale" from "the batch is stale".

## Reproduce

```bash
pip install -r requirements.txt
git clone https://github.com/THUDM/slime && git -C slime checkout d07f0eb
git clone --depth 1 --branch v0.5.21 https://github.com/sgl-project/sglang
export SLIME_PATH=$PWD/slime SGLANG_PATH=$PWD/sglang
python -m pytest tests
python src/check_worker.py lags/worker_check.json          # finding 4, under a minute
python src/sweep.py assign,correct,drop,lr,droptis,half    # 232 runs, about 50 minutes on 4 cores
python src/analyze.py && python src/plots.py               # also works from the committed results/runs.json.gz
```

Built with Claude Code.
