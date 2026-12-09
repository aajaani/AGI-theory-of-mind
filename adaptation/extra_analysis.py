"""Analyses behind the Adaptation README.

The two runs where every request went to Claude Opus 5.5: standard and abstract.

    python extra_analysis.py

Writes results/summary.md and figures/total_errors.png, and prints everything.
(The ADDITIONAL mapping below is empty here; it is used when additional data is kept
in results/additional_data/.)
"""

from __future__ import annotations

import datetime
import glob
import json
import statistics as st
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

import analyze
import wcst
from agents import SIMULATED_AGENTS

# Display name -> folder under results/.
MAIN = {
    "standard": "standard_medium_cli_opusonly",
    "abstract": "abstract_medium_cli",
}
ADDITIONAL: dict[str, str] = {}


def load(folder: str) -> dict[int, dict]:
    runs = {}
    for p in glob.glob(f"results/{folder}/run_*.json"):
        if not p.endswith(".refused.json"):
            r = json.load(open(p, encoding="utf-8"))
            runs[r["seed"]] = r
    return runs


def te(runs: dict) -> np.ndarray:
    return np.array([r["metrics"]["total_errors"] for r in runs.values()], dtype=float)


def first_category_errors(r: dict) -> int:
    tfc = r["metrics"]["trials_to_first_category"] or 64
    return sum(not t["correct"] for t in r["trials"][:tfc])


def switches_before_feedback(r: dict) -> tuple[int, int]:
    """(correct, total) on the first trial after a rule change, leaving out cards where
    the old and the new rule point to the same pile."""
    ok = n = 0
    trials = r["trials"]
    for prev, t in zip(trials, trials[1:]):
        if t["rule"] != prev["rule"] and t["card"][prev["rule"]] != t["card"][t["rule"]]:
            n += 1
            ok += t["correct"]
    return ok, n


def errors_after_last_category(r: dict) -> int:
    """Errors after the last scheduled rule change (after 6 categories in the 10-trial versions)."""
    lengths = r.get("run_lengths") or [10] * len(r["rules"])
    return sum(not t["correct"] for t in r["trials"][sum(lengths):])


def models_seen(runs: dict) -> list[str]:
    return sorted({m for r in runs.values() for m in r.get("models_seen", [])})


# --- Printed report ----------------------------------------------------------------

def report_conditions(data: dict[str, dict]) -> None:
    for name, runs in data.items():
        x = te(runs)
        k = int((x < wcst.PASS_THRESHOLD).sum())
        lo, hi = analyze.wilson(k, len(x))
        w = stats.wilcoxon(x - wcst.PASS_THRESHOLD, alternative="less")
        print(f"  {name}: n = {len(x)}, TE M = {x.mean():.2f}, SD = {x.std(ddof=1):.2f}, Mdn = {np.median(x):g}, "
              f"range {x.min():g}-{x.max():g}; TE < 15 in {k}/{len(x)} (95% CI {lo:.0%}-{hi:.0%}); "
              f"Wilcoxon W = {w.statistic:.1f}, p = {w.pvalue:.3g}; models: {', '.join(models_seen(runs))}")


def report_pairs(data: dict[str, dict]) -> None:
    for (a, ra), (b, rb) in combinations(data.items(), 2):
        x, y = te(ra), te(rb)
        u = stats.mannwhitneyu(x, y, alternative="two-sided")
        r_rb = 2 * u.statistic / (len(x) * len(y)) - 1
        shared = sorted(set(ra) & set(rb))
        d = np.array([ra[s]["metrics"]["total_errors"] - rb[s]["metrics"]["total_errors"] for s in shared])
        w = stats.wilcoxon(d)
        print(f"  {a} vs {b}: M {x.mean():.2f} vs {y.mean():.2f}, difference {x.mean() - y.mean():+.2f}; "
              f"paired n = {len(d)}, W = {w.statistic:.1f}, p = {w.pvalue:.3g}; "
              f"U = {u.statistic:.1f}, p = {u.pvalue:.3g}, rank-biserial r = {r_rb:.2f}")


def report_breakdown(data: dict[str, dict], ref_name: str) -> None:
    ref = data[ref_name]
    for name, runs in data.items():
        first = [first_category_errors(r) for r in runs.values()]
        later = [r["metrics"]["total_errors"] - f for r, f in zip(runs.values(), first)]
        tail = [errors_after_last_category(r) for r in runs.values()]
        line = (f"  {name}: before first category M = {st.mean(first):.2f}; after M = {st.mean(later):.2f}; "
                f"errors after the last scheduled change: {sum(tail)} in {sum(t > 0 for t in tail)} runs")
        if name != ref_name:
            shared = sorted(set(ref) & set(runs))
            a = [ref[s]["metrics"]["total_errors"] - first_category_errors(ref[s]) for s in shared]
            b = [runs[s]["metrics"]["total_errors"] - first_category_errors(runs[s]) for s in shared]
            w = stats.wilcoxon(a, b)
            line += f"; after first category vs {ref_name}: W = {w.statistic:.1f}, p = {w.pvalue:.3g}"
        print(line)


def report_switches(data: dict[str, dict], ref_name: str) -> None:
    counts = {}
    for name, runs in data.items():
        ok = sum(switches_before_feedback(r)[0] for r in runs.values())
        n = sum(switches_before_feedback(r)[1] for r in runs.values())
        counts[name] = (ok, n)
        print(f"  {name}: {ok}/{n} = {ok / n:.0%}")
    k0, n0 = counts[ref_name]
    for name, (k, n) in counts.items():
        if name != ref_name:
            f = stats.fisher_exact([[k0, n0 - k0], [k, n - k]])
            print(f"  {ref_name} vs {name}: Fisher's exact odds ratio = {f.statistic:.2f}, p = {f.pvalue:.3g}")


def report_replies(data: dict[str, dict]) -> None:
    for name, runs in data.items():
        replies = [(s, i, e["reply"]) for s, r in runs.items() for i, e in enumerate(r["transcript"])]
        wordy = [x for x in replies if len(x[2].strip()) > 2]
        named = [x for x in wordy if any(k in x[2].lower() for k in ("wisconsin", "wcst", "card sort", "card-sort"))]
        print(f"  {name}: {len(wordy)}/{len(replies)} replies with text; {len(named)} name the task")
        for s, i, text in named:
            print(f"      seed {s}, trial {i + 1}: {text.strip()[:100]!r}")


def report_tost(a: dict, b: dict, margin: float = 3.0) -> None:
    analyze.compare("standard", list(a.values()), "abstract", list(b.values()), margin)


def report_simulated() -> None:
    for variant in ("standard", "relabelled", "abstract"):
        v = wcst.VARIANTS[variant]
        vals = [wcst.run_session(SIMULATED_AGENTS["ideal"](s, v.labels), v, s)["metrics"]["total_errors"]
                for s in range(1, 26)]
        print(f"  {variant}: M = {st.mean(vals):.2f}, range {min(vals)}-{max(vals)}")


def report_usage(data: dict[str, dict]) -> None:
    for name, runs in data.items():
        secs = [sum(e["seconds"] for e in r["transcript"]) for r in runs.values()]
        cost = [sum(e.get("notional_cost_usd") or 0 for e in r["transcript"]) for r in runs.values()]
        print(f"  {name}: {st.mean(secs) / 60:.1f} min/run, notional ${st.mean(cost):.2f}/run, ${sum(cost):.0f} total")


# --- results/summary.md --------------------------------------------------------------

def summary_table(data: dict[str, dict]) -> list[str]:
    out = ["| Condition | n | TE mean (SD) | TE median | TE range | TE < 15 | 95% CI | Wilcoxon p (Mdn TE < 15) | Invalid | Models in logs |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for name, runs in data.items():
        x = te(runs)
        k = int((x < wcst.PASS_THRESHOLD).sum())
        lo, hi = analyze.wilson(k, len(x))
        p = stats.wilcoxon(x - wcst.PASS_THRESHOLD, alternative="less").pvalue
        inv = sum(r["metrics"]["invalid_responses"] for r in runs.values())
        out.append(f"| {name} | {len(x)} | {x.mean():.2f} ({x.std(ddof=1):.2f}) | {np.median(x):g} | "
                   f"{x.min():g}–{x.max():g} | {k}/{len(x)} | {lo:.0%}–{hi:.0%} | {p:.2g} | {inv} | "
                   f"{', '.join(models_seen(runs))} |")
    return out


def summary_details(data: dict[str, dict]) -> list[str]:
    out = ["", "Other metrics, mean (SD)"]
    for m in ["perseverative_errors", "non_perseverative_errors", "categories_completed",
              "trials_to_first_category", "conceptual_level_responses_pct", "failure_to_maintain_set"]:
        cells = []
        for name, runs in data.items():
            v = [r["metrics"][m] for r in runs.values() if r["metrics"][m] is not None]
            cells.append(f"{name} {st.mean(v):.2f} ({st.stdev(v):.2f})")
        out.append(f"- {m}: " + "; ".join(cells))

    out += ["", "Pairwise Total Errors (paired Wilcoxon on shared seeds; Mann-Whitney U)"]
    for (a, ra), (b, rb) in combinations(data.items(), 2):
        shared = sorted(set(ra) & set(rb))
        d = [ra[s]["metrics"]["total_errors"] - rb[s]["metrics"]["total_errors"] for s in shared]
        w = stats.wilcoxon(d)
        u = stats.mannwhitneyu(te(ra), te(rb), alternative="two-sided")
        out.append(f"- {a} vs {b}: difference {te(ra).mean() - te(rb).mean():+.2f}; paired n = {len(d)}, "
                   f"W = {w.statistic:.1f}, p = {w.pvalue:.3g}; U = {u.statistic:.1f}, p = {u.pvalue:.3g}")

    out += ["", "Errors before / after the first category; correct switches before any error"]
    for name, runs in data.items():
        first = [first_category_errors(r) for r in runs.values()]
        later = [r["metrics"]["total_errors"] - f for r, f in zip(runs.values(), first)]
        ok = sum(switches_before_feedback(r)[0] for r in runs.values())
        n = sum(switches_before_feedback(r)[1] for r in runs.values())
        out.append(f"- {name}: {st.mean(first):.2f} / {st.mean(later):.2f}; switches {ok}/{n} = {ok / n:.0%}")

    out += ["", "Minutes and notional cost per run"]
    for name, runs in data.items():
        secs = st.mean(sum(e["seconds"] for e in r["transcript"]) for r in runs.values())
        cost = st.mean(sum(e.get("notional_cost_usd") or 0 for e in r["transcript"]) for r in runs.values())
        out.append(f"- {name}: {secs / 60:.1f} min; ${cost:.2f}")
    return out


def write_summary(main: dict[str, dict], extended: dict[str, dict], path: str = "results/summary.md") -> None:
    out = [f"Updated {datetime.datetime.now():%Y-%m-%d %H:%M}", "",
           "## Main: Opus 5.5 only (standard and abstract)", ""]
    out += summary_table(main) + summary_details(main)
    if len(extended) > len(main):
        out += ["", "## Extended data: main runs plus the additional data (whose logs also list Claude Haiku 5.5)", ""]
        out += summary_table(extended) + summary_details(extended)
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nsummary: {path}")


def main() -> None:
    main_data = {name: load(folder) for name, folder in MAIN.items()}
    missing = [name for name, runs in main_data.items() if not runs]
    if missing:
        raise SystemExit(f"no runs found for {missing}")
    additional_data = {name: runs for name, folder in ADDITIONAL.items() if (runs := load(folder))}
    order = ["standard", "standard, first batch (additional data)", "relabelled (additional data)", "abstract"]
    extended = {k: v for k in order if (v := {**main_data, **additional_data}.get(k))}

    print("==== MAIN: Opus 5.5 only ====")
    print("\n== Conditions")
    report_conditions(main_data)
    report_tost(main_data["standard"], main_data["abstract"])
    print("\n== Where the errors fall")
    report_breakdown(main_data, "standard")
    print("\n== Correct on the first trial after a rule change (switch before any error)")
    report_switches(main_data, "standard")
    print("\n== Replies with text, and replies naming the task")
    report_replies(main_data)
    print("\n== Usage")
    report_usage(main_data)
    print("\n== Simulated optimal rule-tracker on the same seeds")
    report_simulated()

    if additional_data:
        print("\n\n==== EXTENDED DATA: main runs plus the additional data (logs also list Claude Haiku 5.5) ====")
        print("\n== Conditions")
        report_conditions(extended)
        print("\n== Pairwise Total Errors")
        report_pairs(extended)
        print("\n== Where the errors fall")
        report_breakdown(extended, "standard")
        print("\n== Correct on the first trial after a rule change (switch before any error)")
        report_switches(extended, "standard")
        print("\n== Replies with text, and replies naming the task")
        report_replies(additional_data)
        print("\n== Usage")
        report_usage(additional_data)

    write_summary(main_data, extended)
    analyze.plot({"Standard": list(main_data["standard"].values()),
                  "Abstract": list(main_data["abstract"].values())}, Path("figures/total_errors.png"))
    if additional_data:
        labels = {"standard": "Standard", "abstract": "Abstract",
                  "standard, first batch (additional data)": "Standard\nfirst batch\n(additional data)",
                  "relabelled (additional data)": "Relabelled\n(additional data)"}
        analyze.plot({labels[k]: list(runs.values()) for k, runs in extended.items()},
                     Path("figures/total_errors_extended_data.png"))


if __name__ == "__main__":
    main()
