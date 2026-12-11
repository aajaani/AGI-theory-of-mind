"""Run InductionBench (Hua et al., ACL 2025) on Claude through Claude Code.

InductionBench asks the model to infer a hidden string-rewriting function from input-output
string pairs and to write it down as a set of rules ("left -> right"). The functions come from
the subregular hierarchy (Input Strictly Local, ISL; Left / Right Output Strictly Local, L_OSL /
R_OSL) and are generated fresh by the benchmark's own code, so the items cannot have been seen
in training. Parameters per setting:
  k                context length of the rules (longer = harder)
  vocab_size       alphabet size
  number_of_rules  number of non-trivial rules in the hidden function
Each task shows sample_size_times x the "characteristic sample" of the function (every string up
to length k plus random extra strings), so prompts grow quickly with k and vocab_size.

Scoring (upstream code, vendor/): the predicted rules are compared with the hidden ones.
  recall         share of the hidden rules found exactly
  precision      share of the predicted rules that are hidden rules
  compatibility  1 if the predicted rules reproduce every shown input-output pair, else 0

Data generation, the prompt and the scoring are the upstream code in vendor/ (Apache 2.0,
https://github.com/Wenyueh/inductive_reasoning_benchmark), unchanged except for a missing
config.py. Only the model call is replaced by headless Claude Code (`claude -p`) with the same
settings as the other induction runs. Each setting is generated from its own fixed seed, so
results resume after an interruption: run the same command again.

Default grid (45 calls): 3 function types x k in {2, 3, 4} x vocab_size 5 x 3 rules x 5 tasks.
The upstream "standard benchmark" uses k 2-4, vocab_size 5-8, 3-5 rules, 10 tasks (1,080 calls).

Examples
  python run_claude.py --dry_run                          # sizes of the prompts, no calls
  python run_claude.py --ks 2 --types ISL --n 2 --output results/pilot.jsonl
  python run_claude.py --output results/grid.jsonl
  python run_claude.py --score results/grid.jsonl
"""
import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor"))
import config  # noqa: E402
from synthetic_data_generation import apply_rule, generate_data, generate_rules  # noqa: E402
from utils import extract_answer  # noqa: E402

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
RUN_KEYS = ["model", "effort", "system_prompt", "sample_size_times", "seed"]
STRIPPED_ENV = {
    "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT",
}
LIMIT_RE = re.compile(r"usage limit|rate limit|limit reached|hit your limit|429|overloaded", re.I)

# Upstream leaderboard (standard benchmark, full grid, weighted average); not the same grid as ours.
REFERENCE = "upstream leaderboard, full standard grid: o3-mini recall 0.29, precision 0.43, compatibility 0.06"


# ---------------------------------------------------------------- scoring (upstream logic)
def evaluate(setting, data, truth, predicted):
    """recall, precision, compatibility exactly as in upstream standard_run.py"""
    if setting.type == "R_OSL":
        predicted = {k[::-1]: v for k, v in predicted.items()}
    correct = sum(1 for key in truth if key in predicted and truth[key] == predicted[key])
    recall = correct / len(truth)
    precision = correct / len(predicted) if predicted else 0.0
    compatible = True
    for inp, out in data.items():
        try:
            if apply_rule(setting, predicted, inp.strip()) != out:
                compatible = False
                break
        except Exception:  # noqa: BLE001
            compatible = False
            break
    return recall, precision, compatible


# ---------------------------------------------------------------- data
def make_setting(t, k, v, r, n, sst):
    return SimpleNamespace(type=t, k=k, vocab_size=v, number_of_rules=min(r, v ** k),
                           num_of_datapoints=n, sample_size_times=sst, repeat=False, model="claude")


def build_items(args):
    items = []
    for t in args.types.split(","):
        for k in [int(x) for x in args.ks.split(",")]:
            for v in [int(x) for x in args.vocabs.split(",")]:
                for r in [int(x) for x in args.rules.split(",")]:
                    s = make_setting(t, k, v, r, args.n, args.sample_size_times)
                    config.vocab = list("abcdefghijklmnopqrstuvwxyz"[:v])
                    random.seed(f"{args.seed}|{t}|{k}|{v}|{r}")
                    rules = generate_rules(s)
                    datapoints = generate_data(s, rules)
                    for i, (data, prompt) in enumerate(datapoints):
                        key = f"{t}|k{k}|v{v}|r{s.number_of_rules}|{i}"
                        items.append({"key": key, "setting": s, "data": data, "prompt": prompt, "truth": rules[i], "i": i})
    return items


# ---------------------------------------------------------------- Claude Code
class CallFailed(Exception):
    pass


class LimitReached(Exception):
    pass


def call_claude(args, prompt):
    cmd = [args.claude_bin, "-p", "--output-format", "json", "--model", args.model, "--effort", args.effort,
           "--tools", "", "--strict-mcp-config", "--safe-mode", "--disable-slash-commands", "--no-chrome",
           "--no-session-persistence", "--permission-mode", "dontAsk", "--system-prompt", args.system_prompt]
    env = {k: v for k, v in os.environ.items() if k not in STRIPPED_ENV}
    env["CLAUDE_CODE_DISABLE_ADVISOR_TOOL"] = "1"
    start = time.time()
    with tempfile.TemporaryDirectory(prefix="ib_claude_") as workdir:
        try:
            proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, env=env, cwd=workdir,
                                  timeout=args.timeout)
        except subprocess.TimeoutExpired:
            raise CallFailed(f"timed out after {args.timeout}s")
    out = proc.stdout.strip()
    try:
        data = json.loads(out.splitlines()[-1]) if out else None
    except json.JSONDecodeError:
        data = None
    if data is None:
        msg = (proc.stderr or proc.stdout or "").strip()[:400]
        raise (LimitReached if LIMIT_RE.search(msg) else CallFailed)(f"exit {proc.returncode}: {msg}")
    if data.get("is_error") or data.get("subtype") != "success":
        msg = f"{data.get('subtype')}: {str(data.get('result'))[:400]}"
        raise (LimitReached if LIMIT_RE.search(msg) else CallFailed)(msg)
    usage = data.get("usage") or {}
    web = sum(v for v in (usage.get("server_tool_use") or {}).values() if isinstance(v, (int, float)))
    if web:
        raise CallFailed("web tools were used despite being disabled")
    return {
        "text": data.get("result") or "",
        "usage": {
            "input_tokens": (usage.get("input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0)
            + (usage.get("cache_read_input_tokens") or 0),
            "output_tokens": usage.get("output_tokens") or 0,
            "thinking_tokens": (usage.get("output_tokens_details") or {}).get("thinking_tokens"),
        },
        "cost_usd_list_price": data.get("total_cost_usd"),
        "models_used": list((data.get("modelUsage") or {}).keys()),
        "num_turns": data.get("num_turns"),
        "seconds": round(time.time() - start, 1),
    }


# ---------------------------------------------------------------- run and score
def load_done(path, settings):
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                for k in RUN_KEYS:
                    if row.get(k) != settings[k]:
                        sys.exit(f"{path} holds results with {k}={row.get(k)!r}; this run has {settings[k]!r}.")
                done.add(row["key"])
    return done


def score(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not rows:
        print("no results yet")
        return
    groups = {}
    for r in rows:
        groups.setdefault((r["type"], r["k"], r["vocab_size"], r["number_of_rules"]), []).append(r)
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    print(f"{os.path.basename(path)}  model={rows[0]['model']}  effort={rows[0]['effort']}  calls={len(rows)}")
    print(f"  {'type':6s} {'k':>2s} {'vocab':>5s} {'rules':>5s} {'n':>3s}  {'recall':>6s} {'prec.':>6s} {'compat.':>7s}  "
          f"{'pairs shown':>11s} {'out tok':>8s}")
    for (t, k, v, nr), rs in sorted(groups.items()):
        print(f"  {t:6s} {k:2d} {v:5d} {nr:5d} {len(rs):3d}  {mean([r['recall'] for r in rs]):6.2f} "
              f"{mean([r['precision'] for r in rs]):6.2f} {mean([r['compatible'] for r in rs]):7.2f}  "
              f"{mean([r['n_pairs'] for r in rs]):11.0f} {mean([r['usage']['output_tokens'] for r in rs]):8.0f}")
    for label, keyf in [("by type", lambda r: r["type"]), ("by k", lambda r: r["k"])]:
        print(f"  {label}:")
        for g in sorted({keyf(r) for r in rows}):
            rs = [r for r in rows if keyf(r) == g]
            print(f"    {str(g):6s} n={len(rs):3d}  recall {mean([r['recall'] for r in rs]):.2f}  "
                  f"precision {mean([r['precision'] for r in rs]):.2f}  compatibility {mean([r['compatible'] for r in rs]):.2f}")
    print(f"  overall (unweighted) recall {mean([r['recall'] for r in rows]):.2f}  precision "
          f"{mean([r['precision'] for r in rows]):.2f}  compatibility {mean([r['compatible'] for r in rows]):.2f}")
    print(f"  turns per call seen: {sorted({r.get('num_turns') for r in rows if r.get('num_turns') is not None})}; "
          f"answers with no rules found: {sum(1 for r in rows if not r['predicted'] or r['predicted'] == {'': ''})}")
    print(f"  reference: {REFERENCE}")


def main():
    p = argparse.ArgumentParser(description="Run InductionBench on Claude via Claude Code.")
    p.add_argument("--types", default="ISL,L_OSL,R_OSL")
    p.add_argument("--ks", default="2,3,4")
    p.add_argument("--vocabs", default="5")
    p.add_argument("--rules", default="3")
    p.add_argument("--n", type=int, default=5, help="tasks per setting")
    p.add_argument("--sample_size_times", type=int, default=2, help="as the upstream standard benchmark")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=os.path.join(HERE, "results", "grid.jsonl"))
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--system_prompt", default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--timeout", type=int, default=2400)
    p.add_argument("--claude_bin", default="")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--score", metavar="RESULTS")
    args = p.parse_args()

    if args.score:
        score(args.score)
        return

    import io, contextlib  # noqa: E401
    with contextlib.redirect_stderr(io.StringIO()):  # silence upstream progress bars
        items = build_items(args)

    if args.dry_run:
        sizes = {}
        for it in items:
            s = it["setting"]
            sizes.setdefault((s.type, s.k, s.vocab_size, s.number_of_rules), []).append((len(it["data"]), len(it["prompt"])))
        for key, v in sizes.items():
            print(key, f"tasks {len(v)}, pairs shown ~{sum(a for a, _ in v) // len(v)}, prompt ~{sum(b for _, b in v) // len(v) // 4} tokens")
        print("\nexample prompt (first item, truncated):\n" + items[0]["prompt"][:1500] + "\n...")
        print("hidden rules of that item:", items[0]["truth"])
        return

    args.claude_bin = args.claude_bin or os.environ.get("CLAUDE_CLI_PATH") or shutil.which("claude")
    if not args.claude_bin:
        sys.exit("claude executable not found; pass --claude_bin")
    settings = {"model": args.model, "effort": args.effort, "system_prompt": args.system_prompt,
                "sample_size_times": args.sample_size_times, "seed": args.seed}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    done = load_done(args.output, settings)
    todo = [it for it in items if it["key"] not in done]
    print(f"{len(items)} tasks: {len(done)} already saved, {len(todo)} to run with {args.workers} workers -> {args.output}",
          flush=True)

    lock, stop = threading.Lock(), threading.Event()

    def run(it):
        if stop.is_set():
            return None
        s = it["setting"]
        res = call_claude(args, it["prompt"])
        predicted = extract_answer(res["text"]) if "<START>" in res["text"] else {}
        recall, precision, compatible = evaluate(s, it["data"], it["truth"], predicted)
        row = dict(settings)
        row.update({"key": it["key"], "type": s.type, "k": s.k, "vocab_size": s.vocab_size,
                    "number_of_rules": s.number_of_rules, "item": it["i"], "n_pairs": len(it["data"]),
                    "truth": it["truth"], "predicted": predicted, "recall": recall, "precision": precision,
                    "compatible": compatible, **res, "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
        with lock:
            with open(args.output, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        return row

    failed = finished = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run, it): it["key"] for it in todo}
        for fut in as_completed(futs):
            try:
                row = fut.result()
                if row is None:
                    continue
                finished += 1
                print(f"[{finished}/{len(todo)}] {row['key']}: recall {row['recall']:.2f} precision {row['precision']:.2f} "
                      f"compatible {row['compatible']}  ({row['usage']['output_tokens']} out tokens, {row['seconds']}s)",
                      flush=True)
            except LimitReached as e:
                if not stop.is_set():
                    print(f"\nUSAGE LIMIT: {e}\nStopping; run the same command again later.", flush=True)
                stop.set()
            except CallFailed as e:
                failed += 1
                print(f"{futs[fut]} failed (not saved, retried on rerun): {e}", flush=True)
    if failed:
        print(f"\n{failed} calls failed; run the same command again to fill them in.")
    print()
    score(args.output)


if __name__ == "__main__":
    main()
