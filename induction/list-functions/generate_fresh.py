"""Generate fresh test pairs for List Functions, to check for memorisation.

For every task, the 8 seen example pairs stay exactly as in Qiu et al.'s
data/list_function.jsonl. Each of the 8 test pairs is replaced by a new one:

  * a new input list, drawn at random so that it resembles the original test input:
      - same length
      - values drawn from the task's 48 known inputs, so small and large numbers
        appear about as often as in the originals (the list itself is still new)
      - no repeated values if the original had none, at least one if it had some
      - the same "shape" on the features the rules depend on (see FEATURES below:
        comparisons between the first elements, which of the rule's constants occur,
        zeros, whether element 1 / the last element can serve as a position, ...)
      - the same output length as the original test pair
  * its output computed by the task's checked Python rule (list_function_rules.py,
    as accepted by validate_rules.py, which reproduces all 48 known examples)
  * never equal to any of the 48 known inputs of the task, nor to another new input

If no input matching every requirement turns up within the attempt budget, the
requirements are relaxed step by step (levels 0-5, see the loop below); an empty
original input cannot be made new, so that pair is kept as it is;
the level used for each pair is recorded in data/list_function_fresh_meta.json.

Usage:
  python validate_rules.py          # once, writes bigbench/validated_rules.json
  python generate_fresh.py          # writes data/list_function_fresh.jsonl
  python generate_fresh.py --seed 7 --out data/list_function_fresh_seed7.jsonl
"""
import argparse
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from list_function_rules import RULES  # noqa: E402
from validate_rules import load_examples  # noqa: E402


def constants_in(rule_text):
    return sorted({int(c) for c in re.findall(r"\d+", rule_text) if int(c) <= 99})


def features(x, consts):
    """the properties the rules branch on; a new input must match the original on all of them"""
    n = len(x)
    f = [
        n,
        len(set(x)) < n,                                 # has repeats
        x.count(0) if n else 0,                          # zeros (delimiters in c247-c250)
        n % 2,
    ]
    if n >= 2:
        f += [x[0] == x[1], x[0] > x[1], x[0] > x[-1], x[0] == x[-1], x[-1] == x[-2]]
    if n >= 3:
        f += [x[1] == x[2], x[1] > x[2]]
    if n >= 1:
        f += [x[0] > 5, x[0] >= 5, x[0] < n, x[0] + 1 < n, x[-1] < n, x[-1] <= n,
              x[0] % 2, x[-1] % 2]
    f += [c in x for c in consts]
    return tuple(f)


def draw_distinct(rng, pool, k, exclude=()):
    """k different values, each drawn from pool (a list with repeats, so common values are
    drawn more often); None if pool has too few different values"""
    if len(set(pool) - set(exclude)) < k:
        return None
    out = []
    while len(out) < k:
        v = rng.choice(pool)
        if v not in out and v not in exclude:
            out.append(v)
    return out


def sample_input(rng, n, pool, distinct):
    """n values drawn from pool, the values of the task's known inputs (so the new lists
    use small and large numbers about as often as the originals do)"""
    if distinct:
        vals = draw_distinct(rng, pool, n)
        if vals is not None:
            return vals
    return [rng.choice(pool) for _ in range(n)]


def sample_same_pattern(rng, x0, pool):
    """new values, same pattern of repeats as x0: positions holding equal values in x0 hold
    equal values in the new list, different ones different; zeros stay zeros"""
    classes = sorted({v for v in x0 if v != 0}, key=x0.index)
    vals = draw_distinct(rng, pool, len(classes), exclude=(0,))
    if vals is None:
        return sample_input(rng, len(x0), pool, False)
    new = dict(zip(classes, vals))
    return [0 if v == 0 else new[v] for v in x0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--attempts", type=int, default=20000, help="random draws per level per test pair")
    p.add_argument("--out", default=os.path.join(HERE, "data", "list_function_fresh.jsonl"))
    args = p.parse_args()

    rng = random.Random(args.seed)
    rule_text = json.load(open(os.path.join(HERE, "bigbench", "rules.json")))
    accepted = json.load(open(os.path.join(HERE, "bigbench", "validated_rules.json")))
    qiu = [json.loads(l) for l in open(os.path.join(HERE, "data", "list_function.jsonl"))]
    known = load_examples()

    out_rows, meta = [], {"seed": args.seed, "attempts": args.attempts, "tasks": {}}
    level_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, "kept_empty": 0, "failed": 0}
    for n in range(1, 251):
        c = f"c{n:03d}"
        task = qiu[n - 1]
        if accepted[str(n)] is None:
            meta["tasks"][c] = {"skipped": "no checked rule"}
            continue
        f = RULES[n][accepted[str(n)]]
        consts = constants_in(rule_text[c])
        known_inputs = {tuple(x) for x, _ in known[n]}
        all_vals = [v for x, _ in known[n] for v in x]
        # values are drawn from the task's known input values, so their spread matches
        pool = all_vals or list(range(10))
        hi = max(pool)
        out_vals = [v for _, y in known[n] for v in y]
        out_lo = min(out_vals + [0])
        out_hi = max(out_vals + [hi])
        max_out_len = max(len(y) for _, y in known[n])

        used, new_tests, levels = set(), [], []
        for t in task["test"]:
            x0 = json.loads(t["input"])
            y0 = f(list(x0))
            target_feat = features(x0, consts)
            distinct = len(set(x0)) == len(x0)
            found, level = None, None
            if not x0:
                # an empty list cannot be made new: keep the original pair
                found, level = (x0, y0), "kept_empty"
            # levels: 0 same repeat pattern + all features + output length; 1 free draw + all
            # features + output length; 2 same pattern + output length; 3 free + output length;
            # 4 free, same length only; 5 free, length within 2 of the original
            for lvl in range(6):
                if found:
                    break
                for _ in range(args.attempts):
                    if lvl in (0, 2):
                        x = sample_same_pattern(rng, x0, pool)
                    elif lvl == 5:
                        m = max(1, len(x0) + rng.choice([-2, -1, 1, 2]))
                        x = sample_input(rng, m, pool, distinct)
                    else:
                        x = sample_input(rng, len(x0), pool, distinct)
                    tx = tuple(x)
                    if tx in known_inputs or tx in used:
                        continue
                    if lvl in (0, 1) and features(x, consts) != target_feat:
                        continue
                    try:
                        y = f(list(x))
                    except Exception:  # noqa: BLE001
                        continue
                    if not isinstance(y, list) or not all(isinstance(v, int) for v in y):
                        continue
                    if len(y) > max_out_len or any(v < out_lo or v > out_hi for v in y):
                        continue
                    if lvl <= 3 and len(y) != len(y0):
                        continue
                    found, level = (x, y), lvl
                    break
            if not found:
                level_counts["failed"] += 1
                levels.append("failed")
                continue
            x, y = found
            used.add(tuple(x))
            level_counts[level] += 1
            levels.append(level)
            new_tests.append({"input": str(x), "output": str(y)})

        if len(new_tests) == len(task["test"]):
            out_rows.append({"idx": task["idx"], "train": task["train"], "test": new_tests})
            meta["tasks"][c] = {"levels": levels}
        else:
            meta["tasks"][c] = {"skipped": "could not generate all test pairs", "levels": levels}

    with open(args.out, "w") as fo:
        for r in out_rows:
            fo.write(json.dumps(r) + "\n")
    meta["level_counts"] = level_counts
    meta_path = os.path.splitext(args.out)[0] + "_meta.json"
    json.dump(meta, open(meta_path, "w"), indent=1)

    total = sum(v for v in level_counts.values())
    print(f"wrote {len(out_rows)} tasks to {args.out}")
    print(f"test pairs: {total}; by level: " + ", ".join(f"{k}: {v}" for k, v in level_counts.items()))
    skipped = [c for c, m in meta["tasks"].items() if "skipped" in m]
    if skipped:
        print("tasks left out:", ", ".join(skipped))


if __name__ == "__main__":
    main()
