"""
Summarise a JustLogic results file (from run_justlogic.py) as a Markdown report.

Usage (from deduction/):
    python justlogic_eval/analyze.py justlogic_eval/results/main.jsonl --md justlogic_eval/results/main_report.md
    python justlogic_eval/analyze.py justlogic_eval/results/pki.jsonl  --md justlogic_eval/results/pki_report.md

Standard library only. Binomial tests are exact and two-sided (same definition as
scipy.stats.binomtest: sum of the probabilities of all outcomes no more likely than the observed one).
"""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

CHANCE = 1 / 3
HUMAN = 0.730  # average human accuracy on JustLogic reported in the paper
LABELS = ["True", "False", "Uncertain"]
FORMS = [  # names as they appear in the generator's `arg` strings ("Tonens" is the authors' spelling)
    ("Modus Ponens", "Modus Ponens"), ("Modus Tollens", "Modus Tonens"),
    ("Hypothetical Syllogism", "Hypothetical Syllogism"),
    ("Disjunctive Syllogism", "Disjunctive Syllogism"),
    ("Reductio ad absurdum", "Reductio Ad Absurdum"),
    ("Constructive Dilemma", "Constructive Dilemma"),
    ("Disjunction Elimination", "Disjunction Elimination"),
]


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def binom_pmf(k, n, p):
    return math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                    + k * math.log(p) + (n - k) * math.log1p(-p))


def binom_test(k, n, p):
    """Exact two-sided binomial test p-value."""
    pk = binom_pmf(k, n, p)
    return min(1.0, sum(q for i in range(n + 1)
                        if (q := binom_pmf(i, n, p)) <= pk * (1 + 1e-7)))


def pct(x):
    return "n/a" if x != x else f"{100 * x:.1f}%"


def acc_row(label, rows):
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    lo, hi = wilson(k, n)
    return f"| {label} | {n} | {pct(k / n) if n else 'n/a'} | {pct(lo)} - {pct(hi)} |"


def fmt_p(p):
    return f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}"


def conclusion_type(arg):
    """FA / FIA label of the top-level conclusion, as in the authors' eval/eval.py."""
    if "Therefore," not in arg:
        return None
    c = arg[arg.index("Therefore,"):].split("\n")[0]
    if re.match(r"Therefore, (\[\d|Either|Not \(If)", c):
        return "FA"
    if re.match(r"Therefore, (Not \[|Not \(Either|If)", c):
        return "FIA"
    return None


def report(rows, path_name):
    mode = rows[0]["mode"]
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    lo, hi = wilson(k, n)
    L = []
    title = "Main evaluation (paragraph + statement)" if mode == "main" else \
        "Prior-knowledge independence test (statement only)"
    L += [f"### {title}", ""]
    models = sorted({m for r in rows for m in r.get("model_ids", [])}) or [rows[0]["model"]]
    L += [f"- Results file: `{path_name}`",
          f"- Model: {', '.join(models)} (CLI `--model {rows[0]['model']}`), "
          f"effort: {rows[0]['effort']}",
          f"- Prompt: `{rows[0]['prompt_file']}` (sha256 {rows[0]["prompt_sha256"]}...)",
          f"- Items: {n}", ""]

    L += ["| | n | Accuracy | 95% CI (Wilson) |", "|---|---|---|---|",
          acc_row("**Overall**", rows), ""]

    unparsed = sum(r["pred"] is None for r in rows)
    auth = sum(r["pred_authors_rule"] == r["gold"] for r in rows)
    L += [f"Unparseable replies (counted wrong): {unparsed}. "
          f"Accuracy with the authors' own lenient parsing rule: {pct(auth / n)} ({auth}/{n}).", ""]

    L += ["**Significance (exact two-sided binomial test)**", "",
          "| Null hypothesis | Accuracy | p-value |", "|---|---|---|",
          f"| Chance (33.3%) | {pct(k / n)} | {fmt_p(binom_test(k, n, CHANCE))} |"]
    if mode == "main":
        L.append(f"| Human average (73.0%) | {pct(k / n)} | {fmt_p(binom_test(k, n, HUMAN))} |")
    L.append("")
    if mode == "pki":
        L += ["For reference, in the paper's version of this test GPT-4 scored 33.7% on JustLogic "
              "(chance 33.3%) and 52.1% on LogiQA 2.0 (chance 25%). Accuracy near chance means "
              "prior knowledge does not help answer the questions.", ""]

    L += ["**Accuracy by reasoning depth**", "",
          "| Depth | n | Accuracy | 95% CI |", "|---|---|---|---|"]
    by_d = defaultdict(list)
    for r in rows:
        by_d[r["depth"]].append(r)
    L += [acc_row(str(d), by_d[d]) for d in sorted(by_d)]
    L.append("")

    L += ["**Accuracy by gold label**", "",
          "| Gold label | n | Accuracy | 95% CI |", "|---|---|---|---|"]
    L += [acc_row(g, [r for r in rows if r["gold"] == g]) for g in LABELS]
    L += ["", "Confusion matrix (rows = gold, columns = prediction):", "",
          "| Gold \\ Pred | True | False | Uncertain | Unparsed |", "|---|---|---|---|---|"]
    cm = Counter((r["gold"], r["pred"]) for r in rows)
    for g in LABELS:
        L.append(f"| {g} | " + " | ".join(str(cm[(g, p)]) for p in LABELS + [None]) + " |")
    L.append("")

    # Do the labels line up with real-world truth? Statements are built from real GenericsKB
    # sentences. The authors' eval/eval.py (eval_by_conclusion_type) classifies the top-level
    # conclusion as factually accurate (FA: plain fact, "Either..", "Not (If..") or factually
    # inaccurate (FIA: "Not [fact]", "Not (Either..", "If.."). A True item's statement is the
    # conclusion and a False item's statement is its negation, so in both cases the gold label
    # matches what world knowledge would say exactly when the conclusion is FA.
    def world(r):
        if r["gold"] == "Uncertain":
            return None
        t = conclusion_type(r["arg"])
        return None if t is None else t == "FA"
    agree = [r for r in rows if world(r) is True]
    contra = [r for r in rows if world(r) is False]
    unc = [r for r in rows if r["gold"] == "Uncertain"]
    tf = agree + contra
    kt = sum(r["correct"] for r in tf)
    L += ["**Accuracy by whether the gold label matches real-world facts** "
          "(the authors' factually-accurate / -inaccurate conclusion split)", "",
          "| Items | n | Accuracy | 95% CI |", "|---|---|---|---|",
          acc_row("True/False items, label = what world knowledge says", agree),
          acc_row("True/False items, label = opposite of world knowledge", contra),
          acc_row("Uncertain items (related real sentence)", unc), ""]
    if tf:
        L += [f"Of the {len(tf)} True/False items, {len(agree)} ({pct(len(agree) / len(tf))}) have a gold label "
              f"that matches world knowledge, so answering from world knowledge alone "
              f"would be right about that often on them. Accuracy on True/False items: "
              f"{pct(kt / len(tf))} (p = {fmt_p(binom_test(kt, len(tf), 0.5))} vs 50%).", ""]
    pg = Counter(r["gold"] for r in rows)
    pp = Counter(r["pred"] for r in rows)
    indep = sum(pg[c] * pp[c] for c in LABELS) / (n * n)
    L += [f"Accuracy expected if predictions were unrelated to the items but kept the same "
          f"label frequencies: {pct(indep)}.", ""]

    if mode == "main":
        d1 = [r for r in rows if r["depth"] == 1]
        L += ["**Accuracy by argument form, depth 1 only** (as in the paper's error analysis: "
              "each depth-1 item uses exactly one form)", "",
              "| Argument form | n | Accuracy | 95% CI |", "|---|---|---|---|"]
        L += [acc_row(name, [r for r in d1 if key in r["arg"]]) for name, key in FORMS]
        L += ["", "**Accuracy by argument form, all depths** (an item counts for every form that "
              "appears anywhere in its argument, so rows overlap)", "",
              "| Argument form | n | Accuracy | 95% CI |", "|---|---|---|---|"]
        L += [acc_row(name, [r for r in rows if key in r["arg"]]) for name, key in FORMS]
        L.append("")

    u = [r["usage"] for r in rows]
    tot = lambda key: sum(x.get(key, 0) for x in u)
    L += ["**Usage**", "",
          "| | Total | Per item |", "|---|---|---|",
          f"| Input tokens (uncached) | {tot('input_tokens'):,} | {tot('input_tokens') / n:,.0f} |",
          f"| Cache write tokens | {tot('cache_write_tokens'):,} | "
          f"{tot('cache_write_tokens') / n:,.0f} |",
          f"| Cache read tokens | {tot('cache_read_tokens'):,} | "
          f"{tot('cache_read_tokens') / n:,.0f} |",
          f"| Output tokens | {tot('output_tokens'):,} | {tot('output_tokens') / n:,.0f} |",
          f"| API-equivalent cost | ${tot('total_cost_usd'):.2f} | "
          f"${tot('total_cost_usd') / n:.3f} |",
          f"| Wall time | {tot('duration_s') / 60:.1f} min | {tot('duration_s') / n:.1f} s |", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--md", help="write the report here as well as printing it")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.results, encoding="utf-8") if l.strip()]
    if not rows:
        raise SystemExit("No results in file.")
    text = report(rows, Path(args.results).name)
    if args.md:
        Path(args.md).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
