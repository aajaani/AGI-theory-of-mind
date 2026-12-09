"""Summarise WCST runs, test them against the <15 Total Errors criterion and compare conditions.

    python analyze.py                       # every results/<condition>/ folder
    python analyze.py --a standard_medium_cli_opusonly --b abstract_medium_cli --margin 3

Writes per_run.csv into the results folder, and a figure only with --figure PATH
(the README figure comes from extra_analysis.py).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

import numpy as np
from scipy import stats

import wcst
from agents import SIMULATED_AGENTS

METRICS = ["total_errors", "perseverative_errors", "non_perseverative_errors",
           "categories_completed", "trials_to_first_category",
           "conceptual_level_responses_pct", "failure_to_maintain_set", "invalid_responses"]


def load(folder: Path) -> tuple[list[dict], int]:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("run_*.json"))
            if not p.name.endswith(".refused.json")]
    refused = len(list(folder.glob("run_*.refused.json")))
    return runs, refused


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def describe(name: str, runs: list[dict], refused: int) -> None:
    te = np.array([r["metrics"]["total_errors"] for r in runs])
    print(f"\n== {name}: n = {len(runs)} runs ({refused} refused and excluded)")
    for m in METRICS:
        vals = [r["metrics"][m] for r in runs if r["metrics"][m] is not None]
        if not vals:
            print(f"  {m:32s} -")
            continue
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        sd = st.stdev(vals) if len(vals) > 1 else 0.0
        missing = f"  ({len(runs) - len(vals)} runs never completed one)" if len(vals) < len(runs) else ""
        print(f"  {m:32s} M = {st.mean(vals):6.2f}, SD = {sd:5.2f}, Mdn = {med:5.1f} [{q1:.1f}, {q3:.1f}]{missing}")

    k = int((te < wcst.PASS_THRESHOLD).sum())
    lo, hi = wilson(k, len(te))
    print(f"  runs with TE < {wcst.PASS_THRESHOLD}: {k}/{len(te)} = {k / len(te):.0%} (95% Wilson CI {lo:.0%}-{hi:.0%})")
    diffs = te - wcst.PASS_THRESHOLD
    if len(te) >= 6 and np.any(diffs != 0):
        w = stats.wilcoxon(diffs, alternative="less")
        print(f"  one-sample Wilcoxon, H1: Mdn TE < {wcst.PASS_THRESHOLD}: W = {w.statistic:.1f}, p = {w.pvalue:.4g}")
    cost = [r["cost_usd"] for r in runs if "cost_usd" in r]
    if cost:
        print(f"  API cost: ${sum(cost):.2f} total, ${st.mean(cost):.2f} per run")


def compare(a_name: str, a: list[dict], b_name: str, b: list[dict], margin: float) -> None:
    x = np.array([r["metrics"]["total_errors"] for r in a], dtype=float)
    y = np.array([r["metrics"]["total_errors"] for r in b], dtype=float)
    print(f"\n== {a_name} vs {b_name} (Total Errors)")
    u = stats.mannwhitneyu(x, y, alternative="two-sided")
    r_rb = 2 * u.statistic / (len(x) * len(y)) - 1
    print(f"  Mann-Whitney U = {u.statistic:.1f}, p = {u.pvalue:.4g}, rank-biserial r = {r_rb:.2f}")

    # The same seed gives the same card order in both variants, so seeds can be paired.
    by_seed = {r["seed"]: r["metrics"]["total_errors"] for r in b}
    pairs = [(r["metrics"]["total_errors"], by_seed[r["seed"]]) for r in a if r["seed"] in by_seed]
    d = np.array([p - q for p, q in pairs], dtype=float)
    if len(d) >= 6 and np.any(d != 0):
        w = stats.wilcoxon(d)
        print(f"  paired by seed (n = {len(d)}): Wilcoxon W = {w.statistic:.1f}, p = {w.pvalue:.4g}, "
              f"Mdn difference = {np.median(d):g}")

    # Equivalence (TOST, Welch): is the mean difference inside +/- margin errors?
    diff = x.mean() - y.mean()
    va, vb = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = math.sqrt(va + vb)
    if se == 0:
        print(f"  mean difference = {diff:.2f}; no variance, TOST not computed")
        return
    df = (va + vb) ** 2 / (va ** 2 / (len(x) - 1) + vb ** 2 / (len(y) - 1))
    p_lower = 1 - stats.t.cdf((diff + margin) / se, df)
    p_upper = stats.t.cdf((diff - margin) / se, df)
    ci = stats.t.ppf(0.95, df) * se
    print(f"  mean difference = {diff:.2f} errors, 90% CI [{diff - ci:.2f}, {diff + ci:.2f}]")
    print(f"  TOST with margin +/-{margin:g}: p = {max(p_lower, p_upper):.4g} "
          f"({'equivalent' if max(p_lower, p_upper) < 0.05 else 'equivalence not shown'})")


def optimal_reference(seeds: list[int]) -> float:
    """Mean Total Errors of the simulated optimal rule-tracker on the same seeds."""
    return st.mean(wcst.run_session(SIMULATED_AGENTS["ideal"](s), wcst.STANDARD, s)["metrics"]["total_errors"]
                   for s in seeds)


def plot(groups: dict[str, list[dict]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Colour follows the variant (categorical slots 1-2); the x-axis labels name each condition.
    colour = {"standard": "#2a78d6", "relabelled": "#eb6834", "abstract": "#1e9e6a"}
    ink, muted, grid = "#1f1f1e", "#6b6a65", "#e4e3dd"
    fig, ax = plt.subplots(figsize=(1.6 + 1.4 * len(groups), 3.8), dpi=200)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    rng = np.random.default_rng(0)
    seeds = sorted({r["seed"] for runs in groups.values() for r in runs})
    for i, (name, runs) in enumerate(groups.items()):
        te = np.array([r["metrics"]["total_errors"] for r in runs])
        xs = i + rng.uniform(-0.15, 0.15, len(te))
        ax.scatter(xs, te, s=22, color=colour[runs[0]["variant"]], edgecolor="#fcfcfb", linewidth=0.8, zorder=3)
        ax.hlines(np.median(te), i - 0.28, i + 0.28, color=ink, linewidth=2, zorder=4)
        ax.text(i + 0.31, np.median(te), f"Mdn {np.median(te):g}", va="center", fontsize=7, color=ink)
    # Reference-line labels sit in the right margin so they never cover the dots.
    margin = ax.get_yaxis_transform()
    ax.axhline(wcst.PASS_THRESHOLD, color=ink, linestyle="--", linewidth=1)
    ax.text(1.01, wcst.PASS_THRESHOLD + 1, "criterion\nTE < 15", transform=margin,
            va="bottom", fontsize=7, color=ink)
    if seeds:
        opt = optimal_reference(seeds)
        ax.axhline(opt, color=muted, linestyle=":", linewidth=1)
        ax.text(1.01, opt - 1, f"optimal\nrule-tracker\n(simulated)\nM = {opt:.1f}", transform=margin,
                va="top", fontsize=7, color=muted)
    ax.set_xticks(range(len(groups)), [n.replace("_", "\n") for n in groups], fontsize=8, color=ink)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, 64)
    ax.set_ylabel("Total Errors (of 64 trials)", fontsize=8, color=ink)
    ax.tick_params(axis="y", labelsize=7, colors=muted)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=grid, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.set_title("WCST-64 Total Errors per run", fontsize=9, color=ink, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    print(f"\nfigure: {path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--a", help="condition folder for the comparison (default: first found)")
    p.add_argument("--b", help="second condition folder")
    p.add_argument("--margin", type=float, default=3.0, help="equivalence margin in errors")
    p.add_argument("--figure", type=Path, default=None, help="also draw the Total Errors plot to this path")
    args = p.parse_args()

    groups, refused = {}, {}
    folders = [f for f in args.results.iterdir() if f.is_dir()]
    for folder in sorted(folders, key=lambda f: (not f.name.startswith("standard"), f.name)):
        runs, n_ref = load(folder)
        if runs:
            groups[folder.name], refused[folder.name] = runs, n_ref
    if not groups:
        raise SystemExit(f"no runs under {args.results}/")

    for name, runs in groups.items():
        describe(name, runs, refused[name])
    names = list(groups)
    a, b = args.a or names[0], args.b or (names[1] if len(names) > 1 else None)
    if b:
        compare(a, groups[a], b, groups[b], args.margin)

    with open(args.results / "per_run.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "seed", "rule_order", "effort", "cost_usd", *METRICS, "passes_threshold"])
        for name, runs in groups.items():
            for r in runs:
                m = r["metrics"]
                w.writerow([name, r["seed"], r["rule_order"], r.get("effort"), r.get("cost_usd"),
                            *[m[k] for k in METRICS], m["passes_threshold"]])
    if args.figure:
        plot(groups, args.figure)


if __name__ == "__main__":
    main()
