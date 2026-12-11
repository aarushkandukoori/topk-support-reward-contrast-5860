# Top-K Rollout Support and Reward Contrast in a Toy Model

A small synthetic model that maps how the top-K rollout support changes the share of mixed-reward groups and the share of prompts that become unreachable as a toy policy sharpens over training.

Inspired by Li et al., Adaptive Decoding Methods for Token-Efficient Reinforcement Learning (arXiv:2610.25860). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/topk-support-reward-contrast-5860/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Mixed-reward group share, early, K=10 (fraction) | 0.056 |
| Mixed-reward group share, early, full support (fraction) | 0.0071 |
| Mixed-reward group share, late, K=10 (fraction) | 0.2143 |
| Mixed-reward group share, late, full support (fraction) | 0.1647 |
| Unreachable prompt share, early, K=10 (fraction) | 0.542 |
| Unreachable prompt share, late, K=10 (fraction) | 0.164 |
| Probability mass beyond rank 20, early (fraction) | 0.4273 |
| Probability mass beyond rank 20, late (fraction) | 0.0789 |
| Largest gap, sampled vs exact mixed rate | 0.0076 |
| Support with most mixed groups, early | K=5 |
| Support with most mixed groups, late | K=5 |

- In this toy run, the smallest support (K=5) gave the highest share of mixed-reward groups at every progress level, for example 0.093 at K=5 against 0.007 with full support at s=0.0.
- The mixed-reward rate rose as the toy policy sharpened for every support, from 0.056 to 0.2143 at K=10 and from 0.0071 to 0.1647 with full support.
- Top-K also made some prompts unsolvable. At K=10, 0.542 of prompts were unreachable early, and this fell to 0.164 late.
- Under full support, the probability mass beyond rank 20 fell from 0.427 early to 0.079 late, so a top-K cutoff removes less as the toy policy sharpens.
- Sampled estimates from actual token draws stayed within 0.0076 of the exact values.

## Limits

- All prompts and the policy are synthetic and hand-built by the code. Nothing here uses the paper's data, models or training runs, and no training happens.
- It looks at only one channel, reward contrast within a group, with fixed-length rollouts. The paper itself notes that mixed-reward-group diagnostics do not clearly explain its gain.
- This is a toy illustration, not a test of the paper's method. The sampled check covers only the draws in this run.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
