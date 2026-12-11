"""Entry point for the toy demo. Run from the repo root with

    python3 src/run_demo.py

(or ./run.sh). Needs only the Python 3 standard library. If matplotlib is
installed it draws the figure; otherwise a built-in PNG writer does.
results/results.json is the same either way.

Toy illustration on synthetic data only. Inspired by Li et al., Adaptive
Decoding Methods for Token-Efficient Reinforcement Learning (arXiv:2610.25860).

For each toy progress level s and each top-K support, the script computes
(1) the share of rollout groups with mixed rewards, the only groups that carry
reward contrast in group-relative training, and (2) the share of prompts that
the support makes impossible to solve. Exact values come from a closed form,
and a sampled estimate checks it. Rollouts have a fixed length in this toy,
so mixed groups per attempted token is proportional to the mixed-group rate.
This looks at one channel only (reward contrast within a group); the paper's
abstract notes that mixed-reward-group diagnostics do not clearly explain
its gain.
"""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_model as tm  # noqa: E402
import plot_png  # noqa: E402

N_PROMPTS = 500
GROUPS_PER_PROMPT = 10
SKILLS = [j / 10.0 for j in range(11)]
SUPPORTS = [5, 10, 20, 50, tm.V]
# (line style, marker, gray level) so the figure reads in black and white
STYLES = [("-", "o", "0.0"), ("--", "s", "0.3"), ("-.", "^", "0.45"),
          (":", "D", "0.55"), ("-", "x", "0.0")]


def label(k):
    """Readable name for a support size."""
    return "full" if k == tm.V else f"K={k}"


def run_grid():
    """Compute exact, sampled and unreachable values on the (K, s) grid."""
    d, u = tm.make_prompts(N_PROMPTS, seed=0)
    rng = random.Random(1)
    nk, ns = len(SUPPORTS), len(SKILLS)
    exact = [[0.0] * ns for _ in range(nk)]
    sampled = [[0.0] * ns for _ in range(nk)]
    unreach = [[0.0] * ns for _ in range(nk)]
    for j, s in enumerate(SKILLS):
        ranks = tm.correct_ranks(d, u, s)
        a = tm.sharpness(s)
        for i, k in enumerate(SUPPORTS):
            exact[i][j], unreach[i][j] = tm.exact_stats(ranks, a, k)
            sampled[i][j] = tm.sampled_mixed_rate(
                ranks, a, k, GROUPS_PER_PROMPT, rng)
    return exact, sampled, unreach


def _figure_matplotlib(plt, exact, sampled, unreach, path):
    """Two panels. Left is the mixed-group rate, right is the unreachable share."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.3))
    for i, k in enumerate(SUPPORTS):
        ls, mk, col = STYLES[i]
        lw = 2.4 if k == tm.V else 1.4
        axes[0].plot(SKILLS, exact[i], ls, color=col, lw=lw)
        axes[0].plot(SKILLS, sampled[i], mk, color=col, mfc="none", ms=5)
        axes[1].plot(SKILLS, unreach[i], ls, color=col, lw=lw, marker=mk,
                     mfc="none", ms=5, label=label(k))
    axes[0].set_xlabel("toy training progress s")
    axes[0].set_ylabel(f"share of mixed-reward groups (G={tm.G})")
    axes[0].set_title("Reward contrast per group", fontsize=10)
    axes[0].text(0.03, 0.97, "lines exact, markers sampled",
                 transform=axes[0].transAxes, va="top", fontsize=8)
    axes[1].set_xlabel("toy training progress s")
    axes[1].set_ylabel("share of prompts unreachable")
    axes[1].set_title("Prompts cut off by top-K", fontsize=10)
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].legend(fontsize=8, title="rollout support", title_fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("Synthetic data toy. Rollout support vs reward contrast",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _gray(col):
    return int(round(float(col) * 255))


def _figure_builtin(exact, sampled, unreach, path):
    """Same two panels drawn with the standard-library PNG writer."""
    W, H = 900, 560
    c = plot_png.Canvas(W, H)
    c.text(W / 2, 10, "Synthetic data toy. Rollout support vs reward contrast",
           scale=2, anchor="center")

    top_mixed = max(max(row) for row in exact + sampled)
    ymax = min(1.0, math.ceil(top_mixed * 10) / 10 + 0.1)
    step = 0.1 if ymax <= 0.5 else 0.2
    yt_left = [round(i * step, 1) for i in range(int(ymax / step + 1e-9) + 1)]
    yt_right = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    xt = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    panels = [
        (70, "Reward contrast per group",
         f"y: share of mixed-reward groups (G={tm.G})", (0.0, ymax), yt_left),
        (520, "Prompts cut off by top-K",
         "y: share of prompts unreachable", (-0.02, 1.02), yt_right),
    ]
    axes = []
    for left, title, ydesc, ylim, yt in panels:
        right = left + 350
        c.text((left + right) / 2, 44, title, scale=2, anchor="center")
        c.text(left, 66, ydesc)
        ax = plot_png.Axes(c, left, 82, right, 430, (0.0, 1.0), ylim)
        ax.grid(xt, yt)
        c.text((left + right) / 2, 454, "toy training progress s",
               anchor="center")
        axes.append(ax)

    for i, k in enumerate(SUPPORTS):
        ls, mk, col = STYLES[i]
        g = _gray(col)
        width = 3 if k == tm.V else 2
        dash = plot_png.DASHES[ls]
        axes[0].plot(SKILLS, exact[i], g, width, dash)
        axes[0].markers(SKILLS, sampled[i], mk, g)
        axes[1].plot(SKILLS, unreach[i], g, width, dash)
        axes[1].markers(SKILLS, unreach[i], mk, g)
    for ax in axes:
        ax.box()

    # legend row under both panels
    sc = 2
    head = "rollout support:"
    labels = [label(k) for k in SUPPORTS]
    entry_w = [36 + plot_png.text_width(t, sc) + 22 for t in labels]
    head_w = plot_png.text_width(head, sc) + 14
    x = (W - head_w - sum(entry_w)) / 2.0
    y = 486
    c.text(x, y, head, scale=sc)
    x += head_w
    for i, k in enumerate(SUPPORTS):
        ls, mk, col = STYLES[i]
        g = _gray(col)
        c.polyline([(x, y + 7), (x + 30, y + 7)], g,
                   3 if k == tm.V else 2, plot_png.DASHES[ls])
        c.marker(x + 15, y + 7, mk, g)
        c.text(x + 36, y, labels[i], scale=sc)
        x += entry_w[i]
    c.text(W / 2, 525,
           "Left panel: lines exact, markers sampled. Right panel: exact.",
           anchor="center")
    c.save_png(path)


def make_figure(exact, sampled, unreach, path):
    """Draw the figure with matplotlib if available, else the built-in writer."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # not installed or broken install
        _figure_builtin(exact, sampled, unreach, path)
        return "built-in PNG writer (matplotlib not available)"
    _figure_matplotlib(plt, exact, sampled, unreach, path)
    return "matplotlib"


def main():
    """Run the grid, print a summary, write results.json and figure.png."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "results")
    os.makedirs(out_dir, exist_ok=True)

    exact, sampled, unreach = run_grid()
    nk, ns = len(SUPPORTS), len(SKILLS)
    best = []
    for j in range(ns):
        i_best = max(range(nk), key=lambda i: exact[i][j])  # first on ties
        best.append(label(SUPPORTS[i_best]))
    mc_err = max(abs(sampled[i][j] - exact[i][j])
                 for i in range(nk) for j in range(ns))
    i10 = SUPPORTS.index(10)
    ifull = SUPPORTS.index(tm.V)
    tail_early = tm.tail_mass(tm.sharpness(SKILLS[0]), 20)
    tail_late = tm.tail_mass(tm.sharpness(SKILLS[-1]), 20)

    print("Toy illustration on synthetic data. Not a model of any real run.")
    print("Mixed-reward group rate (exact) by toy progress s and support:")
    print("   s   " + "".join(f"{label(k):>8}" for k in SUPPORTS) + "    best")
    for j, s in enumerate(SKILLS):
        row = "".join(f"{exact[i][j]:8.3f}" for i in range(nk))
        print(f"  {s:.1f} {row}    {best[j]}")
    print(f"Unreachable share at K=10: early {unreach[i10][0]:.3f}, "
          f"late {unreach[i10][-1]:.3f}")
    print(f"Full-support tail mass beyond rank 20: early {tail_early:.3f}, "
          f"late {tail_late:.3f}")
    print(f"Largest gap between sampled and exact mixed rate: {mc_err:.4f}")

    results = {
        "mixed_early_k10": round(exact[i10][0], 4),
        "mixed_early_full": round(exact[ifull][0], 4),
        "mixed_late_k10": round(exact[i10][-1], 4),
        "mixed_late_full": round(exact[ifull][-1], 4),
        "unreach_early_k10": round(unreach[i10][0], 4),
        "unreach_late_k10": round(unreach[i10][-1], 4),
        "tail20_early": round(tail_early, 4),
        "tail20_late": round(tail_late, 4),
        "mc_max_abs_err": round(mc_err, 4),
        "best_k_early": best[0],
        "best_k_late": best[-1],
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    backend = make_figure(exact, sampled, unreach,
                          os.path.join(out_dir, "figure.png"))
    print(f"Wrote results/results.json and results/figure.png ({backend})")


if __name__ == "__main__":
    main()
