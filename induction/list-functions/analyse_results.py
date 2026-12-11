"""Analyse the List Functions runs and write analysis/summary.txt and analysis/per_task.csv.

Inputs (in results/, all produced by run_claude.py):
  original   original_grouped.jsonl (or pilot.jsonl)   Qiu et al. data, grouped calls
  fresh      fresh_grouped.jsonl                        same rules + examples, new test pairs
  ood        ood_grouped.jsonl                          same rules + examples, longer test lists
  single     check_single.jsonl                         25 sampled tasks, one call per test input

Accuracy definitions (as in Qiu et al.):
  raw accuracy   mean over tasks of the share of a task's test outputs that are correct
  task accuracy  share of tasks with every test output correct
Confidence intervals: 95% bootstrap over tasks (10,000 resamples, seed 0).

Usage: python analyse_results.py
"""
import csv
import json
import os
import random
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "analysis")
B = 10000

HUMAN = 45.9   # Rule (2020), human guessing-game accuracy, as reported by Qiu et al. (2024)
GPT4 = (65.1, 39.6)  # Qiu et al. (2024), GPT-4 IO prompting, raw / task
# BIG-bench tasks whose rule text disagrees with their own examples (see list_function_rules.py)
CORRECTED = {23, 24, 53, 55, 94, 113, 142, 150, 152, 179, 180, 190, 211, 224, 231, 234, 242}


def load(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return None
    per_task, tokens = {}, {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        d = per_task.setdefault(r["idx"], {})
        if r.get("test_index") is None:
            for i, c in enumerate(r["correct"]):
                d[i] = bool(c)
        else:
            d[r["test_index"]] = bool(r["correct"][0])
        tokens[r["idx"]] = tokens.get(r["idx"], 0) + r["usage"]["output_tokens"]
        d["_n"] = r["n_tests"]
    out = {}
    for k, d in per_task.items():
        n = d.pop("_n")
        if len(d) == n:
            out[k] = [d[i] for i in range(n)]
    return {"tasks": out, "tokens": tokens, "file": name}


def raw_acc(tasks, ids):
    return sum(sum(tasks[i]) / len(tasks[i]) for i in ids) / len(ids)


def task_acc(tasks, ids):
    return sum(all(tasks[i]) for i in ids) / len(ids)


def boot(fn, ids, seed=0):
    rng = random.Random(seed)
    vals = sorted(fn([rng.choice(ids) for _ in ids]) for _ in range(B))
    return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


def exact_binom_two_sided(b, c):
    """exact two-sided McNemar / sign test p-value for b vs c discordant counts"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    os.makedirs(OUT, exist_ok=True)
    rules = json.load(open(os.path.join(HERE, "bigbench", "rules.json")))
    orig = load("original_grouped.jsonl") or load("pilot.jsonl")
    sets = {"Original": orig, "Fresh": load("fresh_grouped.jsonl"), "OOD": load("ood_grouped.jsonl")}
    sets = {k: v for k, v in sets.items() if v}
    single = load("check_single.jsonl")
    lines = []
    p = lines.append

    p("LIST FUNCTIONS (Rule, 2020; data from Qiu et al., 2024) - claude-opus-5-5, medium effort, Claude Code")
    p("Grouped calls: one call per task, all test inputs at once. Pass@1, exact match.")
    p("")
    p("ACCURACY (95% bootstrap interval over tasks)")
    p(f"  {'set':9s} {'tasks':>5s} {'tests':>5s}  {'raw accuracy':>24s}  {'task accuracy':>24s}  {'out tokens/task':>15s}")
    for name, s in sets.items():
        t = s["tasks"]
        ids = sorted(t)
        lo, hi = boot(lambda x: raw_acc(t, x), ids)
        tlo, thi = boot(lambda x: task_acc(t, x), ids)
        ntest = len(t[ids[0]])
        tok = sum(s["tokens"][i] for i in ids) / len(ids)
        p(f"  {name:9s} {len(ids):5d} {ntest:5d}  {pct(raw_acc(t, ids)):>7s} [{pct(lo)}, {pct(hi)}]  "
          f"{pct(task_acc(t, ids)):>7s} [{pct(tlo)}, {pct(thi)}]  {tok:15.0f}")
    p(f"  reference: GPT-4 IO prompting {GPT4[0]}% raw / {GPT4[1]}% task (Qiu et al.); humans {HUMAN}% (Rule, 2020)")
    p("  note: OOD has 6 test pairs per task (8 elsewhere), so its task accuracy is not directly comparable;")
    p("        compare raw accuracy.")
    p("")

    p("BY DIFFICULTY (c001-c100 described as easier to model, c101-c250 as harder)")
    for name, s in sets.items():
        t = s["tasks"]
        a = [i for i in t if i < 100]
        b = [i for i in t if i >= 100]
        p(f"  {name:9s} c001-c100 raw {pct(raw_acc(t, a)):>6s} task {pct(task_acc(t, a)):>6s}   "
          f"c101-c250 raw {pct(raw_acc(t, b)):>6s} task {pct(task_acc(t, b)):>6s}")
    p("")

    o = orig["tasks"]
    if "Fresh" in sets:
        f = sets["Fresh"]["tasks"]
        ids = sorted(set(o) & set(f))
        both = only_o = only_f = neither = 0
        for i in ids:
            for a, b in zip(o[i], f[i]):
                both += a and b
                only_o += a and not b
                only_f += b and not a
                neither += not a and not b
        diff = lambda x: raw_acc(f, x) - raw_acc(o, x)  # noqa: E731
        lo, hi = boot(diff, ids)
        p("MEMORISATION CHECK: ORIGINAL vs FRESH TEST PAIRS (fresh pair i generated from original pair i)")
        p(f"  raw accuracy  original {pct(raw_acc(o, ids))}  fresh {pct(raw_acc(f, ids))}  "
          f"difference {100 * diff(ids):+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        p(f"  test pairs: correct in both {both}, only original {only_o}, only fresh {only_f}, neither {neither}")
        p(f"  exact McNemar p = {exact_binom_two_sided(only_o, only_f):.3f}")
        meta_path = os.path.join(HERE, "data", "list_function_fresh_meta.json")
        if os.path.exists(meta_path):
            meta = json.load(open(meta_path))
            strict_ok = strict_n = 0
            for i in ids:
                levels = meta["tasks"][f"c{i + 1:03d}"]["levels"]
                for lvl, c in zip(levels, f[i]):
                    if lvl == 0:
                        strict_n += 1
                        strict_ok += c
            p(f"  fresh pairs that met every generation requirement (level 0): {strict_n}, "
              f"accuracy {pct(strict_ok / strict_n)}")
        p("")

    if "OOD" in sets:
        d = sets["OOD"]["tasks"]
        ids = sorted(set(o) & set(d))
        per = {i: sum(d[i]) / len(d[i]) - sum(o[i]) / len(o[i]) for i in ids}
        worse = sum(v < 0 for v in per.values())
        better = sum(v > 0 for v in per.values())
        lo, hi = boot(lambda x: sum(per[i] for i in x) / len(x), ids)
        p("GENERALISATION CHECK: ORIGINAL vs OOD (longer test lists; test pairs differ, so compared per task)")
        p(f"  raw accuracy  original {pct(raw_acc(o, ids))}  OOD {pct(raw_acc(d, ids))}  "
          f"mean per-task difference {100 * sum(per.values()) / len(ids):+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        p(f"  tasks worse on OOD {worse}, better {better}, unchanged {len(ids) - worse - better}; "
          f"sign test p = {exact_binom_two_sided(worse, better):.4f}")
        p("")

    if single:
        s = single["tasks"]
        ids = sorted(set(s) & set(o))
        a = b = 0
        for i in ids:
            for x, y in zip(o[i], s[i]):
                a += x and not y
                b += y and not x
        p(f"PROMPT CHECK: GROUPED vs ONE CALL PER TEST INPUT (Qiu et al.'s protocol), {len(ids)} random tasks (seed 42)")
        p(f"  single  raw {pct(raw_acc(s, ids))} ({sum(sum(s[i]) for i in ids)}/{8 * len(ids)})  task {pct(task_acc(s, ids))}")
        p(f"  grouped raw {pct(raw_acc(o, ids))} ({sum(sum(o[i]) for i in ids)}/{8 * len(ids)})  task {pct(task_acc(o, ids))}")
        p(f"  test outputs right only grouped {a}, only single {b}; exact McNemar p = {exact_binom_two_sided(a, b):.3f}")
        diff_tasks = [i for i in ids if o[i] != s[i]]
        p(f"  tasks that differ: {', '.join(str(i) for i in diff_tasks) or 'none'}")
        p("")

    p("FAILURES (task idx = BIG-bench c{idx+1}; score = correct test outputs)")
    failing = {name: {i for i, v in s["tasks"].items() if not all(v)} for name, s in sets.items()}
    allfail = set.intersection(*failing.values()) if failing else set()
    for name, fs in failing.items():
        p(f"  {name:9s} {len(fs):3d} tasks: {', '.join(str(i) for i in sorted(fs))}")
    p(f"  failing in every set ({len(allfail)}):")
    for i in sorted(allfail):
        scores = "  ".join(f"{n} {sum(s['tasks'][i])}/{len(s['tasks'][i])}" for n, s in sets.items())
        mark = " (BIG-bench text; examples differ)" if i + 1 in CORRECTED else ""
        p(f"    {i:3d}  {scores}   rule: {rules[f'c{i + 1:03d}']}{mark}")
    p("")
    p("Caveats: the human figure comes from a different protocol (examples shown one at a time with")
    p("feedback, Rule 2020) and is an average, so no percentile can be computed. 17 BIG-bench rule texts")
    p("disagree with their own examples; the fresh set follows the examples (see list_function_rules.py).")

    text = "\n".join(lines)
    open(os.path.join(OUT, "summary.txt"), "w").write(text + "\n")
    print(text)

    with open(os.path.join(OUT, "per_task.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        names = list(sets)
        w.writerow(["idx", "bigbench_task", "rule"] + [f"{n.lower()}_correct" for n in names]
                   + [f"{n.lower()}_tests" for n in names] + [f"{n.lower()}_out_tokens" for n in names])
        for i in sorted(o):
            row = [i, f"c{i + 1:03d}", rules[f"c{i + 1:03d}"]]
            row += [sum(sets[n]["tasks"][i]) if i in sets[n]["tasks"] else "" for n in names]
            row += [len(sets[n]["tasks"][i]) if i in sets[n]["tasks"] else "" for n in names]
            row += [sets[n]["tokens"].get(i, "") for n in names]
            w.writerow(row)
    print(f"\nwrote {os.path.join(OUT, 'summary.txt')} and per_task.csv")


if __name__ == "__main__":
    main()
