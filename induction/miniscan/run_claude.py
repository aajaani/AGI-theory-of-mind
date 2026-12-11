"""Run MiniSCAN (Lake et al., 2019; Nye et al., 2020) on Claude through Claude Code.

Data: Qiu et al. (2024), "Phenomenal Yet Puzzling", data/scan.jsonl and data/scan_rand.jsonl:
100 tasks, each a small invented grammar: 14 seen example pairs ("train") mapping made-up
words to output sequences, and 10 unseen test pairs ("test").
  scan.jsonl       outputs are colour words (RED, BLUE, GREEN, YELLOW)
  scan_rand.jsonl  the same grammars with the colour words replaced by random made-up words
https://github.com/linlu-qiu/lm-inductive-reasoning

Prompt: Qiu et al.'s input-output prompt for MiniSCAN in their Claude version. Two modes:
  grouped  one call per task, asking for all test outputs at once (default; 100 calls)
  single   one call per test input, exactly as Qiu et al. did (10 calls per task)

Each call is headless Claude Code (`claude -p`) on your subscription login, with the
same settings as the ARC and List Functions runs. Results are appended to a JSONL file
one line per call, so an interrupted run resumes when you run the same command again.

Examples
  python run_claude.py --dry_run --limit 1
  python run_claude.py --limit 5 --output results/pilot.jsonl
  python run_claude.py --output results/scan_grouped.jsonl
  python run_claude.py --data data/scan_rand.jsonl --output results/scan_rand_grouped.jsonl
  python run_claude.py --score results/scan_grouped.jsonl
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

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "data", "scan.jsonl")
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."  # same as the ARC adapter

# Settings that must match for rows to be appended to an existing results file.
RUN_KEYS = ["mode", "model", "effort", "data_file", "system_prompt"]

# Removed from the child environment so `claude -p` runs on the subscription login,
# not on API credits or a cloud provider, and does not think it runs inside a session.
STRIPPED_ENV = {
    "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT",
}

# ---------------------------------------------------------------- prompts
# Qiu et al., prompts/scan.py
EXAMPLE_PROMPT = "Input: {input}\nOutput: {output}"

SINGLE_PROMPT = """Generate an output corresponding to the given input based on the following examples.

{examples}

Your input:
Input: {test_input}

Please format your output as follows:

Output: <Your output>"""

# The same prompt with all test inputs of a task in one call (our change; see README).
GROUPED_PROMPT = """Generate an output corresponding to each of the given inputs based on the following examples.

{examples}

Your inputs:
{test_inputs}

Please format your outputs as follows:

{output_format}"""


def format_examples(examples):
    return "\n".join(EXAMPLE_PROMPT.format(input=ex["input"], output=ex["output"]) for ex in examples)


def build_prompt(task, mode, test_index=None):
    examples = format_examples(task["train"])
    if mode == "single":
        return SINGLE_PROMPT.format(examples=examples, test_input=task["test"][test_index]["input"])
    n = len(task["test"])
    test_inputs = "\n".join(f"Input {i + 1}: {t['input']}" for i, t in enumerate(task["test"]))
    output_format = "\n".join(f"Output {i + 1}: <Your output>" for i in range(n))
    return GROUPED_PROMPT.format(examples=examples, test_inputs=test_inputs, output_format=output_format)


# ---------------------------------------------------------------- parsing and scoring
STRIP = "`'\"*.,;:[](){}<>"


def to_words(s):
    """'RED  BLUE.' -> ['red', 'blue']; None if empty. Case and surrounding punctuation are ignored."""
    if s is None:
        return None
    words = [w.strip(STRIP).lower() for w in s.split()]
    words = [w for w in words if w]
    return words or None


def parse_single(text):
    found = re.findall(r"Output\s*:\s*(.*)", text or "")
    return to_words(found[-1]) if found else None


def parse_grouped(text, n):
    preds = [None] * n
    # Last "Output k: ..." line wins, so a model that revises an answer is scored on the final one.
    for k, rest in re.findall(r"Output\s*(\d+)\s*:\s*(.*)", text or ""):
        k = int(k) - 1
        if 0 <= k < n:
            preds[k] = to_words(rest)
    return preds


# ---------------------------------------------------------------- Claude Code
class CallFailed(Exception):
    pass


class LimitReached(Exception):
    pass


LIMIT_RE = re.compile(r"usage limit|rate limit|limit reached|hit your limit|429|overloaded", re.I)


def find_claude(path):
    exe = path or os.environ.get("CLAUDE_CLI_PATH") or shutil.which("claude")
    if not exe:
        sys.exit("claude executable not found. Install Claude Code and run `claude` once to log in, or pass --claude_bin.")
    return exe


def call_claude(args, prompt):
    cmd = [
        args.claude_bin, "-p",
        "--output-format", "json",
        "--model", args.model,
        "--effort", args.effort,
        "--tools", "",               # no built-in tools (incl. web search/fetch, bash, files)
        "--strict-mcp-config",       # no MCP servers
        "--safe-mode",               # no CLAUDE.md, skills, plugins, hooks
        "--disable-slash-commands",
        "--no-chrome",
        "--no-session-persistence",
        "--permission-mode", "dontAsk",
        "--system-prompt", args.system_prompt,
    ]
    env = {k: v for k, v in os.environ.items() if k not in STRIPPED_ENV}
    env["CLAUDE_CODE_DISABLE_ADVISOR_TOOL"] = "1"  # stays on even with --tools "" otherwise
    start = time.time()
    with tempfile.TemporaryDirectory(prefix="miniscan_claude_") as workdir:
        try:
            proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                                  env=env, cwd=workdir, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            raise CallFailed(f"timed out after {args.timeout}s")
    out = proc.stdout.strip()
    try:
        data = json.loads(out.splitlines()[-1]) if out else None
    except json.JSONDecodeError:
        data = None
    if data is None:
        msg = (proc.stderr or proc.stdout or "").strip()[:400]
        if LIMIT_RE.search(msg):
            raise LimitReached(msg)
        raise CallFailed(f"exit {proc.returncode}, no JSON output: {msg}")
    if data.get("is_error") or data.get("subtype") != "success":
        msg = f"{data.get('subtype')}: {str(data.get('result'))[:400]}"
        if LIMIT_RE.search(msg):
            raise LimitReached(msg)
        raise CallFailed(msg)

    usage = data.get("usage") or {}
    server_tools = usage.get("server_tool_use") or {}
    web = sum(v for v in server_tools.values() if isinstance(v, (int, float)))
    if web:
        raise CallFailed(f"web tools were used despite being disabled: {server_tools}")
    return {
        "text": data.get("result") or "",
        "stop_reason": data.get("stop_reason"),
        "usage": {
            "input_tokens": (usage.get("input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0)
            + (usage.get("cache_read_input_tokens") or 0),
            "output_tokens": usage.get("output_tokens") or 0,
            "thinking_tokens": (usage.get("output_tokens_details") or {}).get("thinking_tokens"),
        },
        "cost_usd_list_price": data.get("total_cost_usd"),  # not billed on a subscription
        "models_used": list((data.get("modelUsage") or {}).keys()),
        "num_turns": data.get("num_turns"),
        "permission_denials": len(data.get("permission_denials") or []),
        "session_id": data.get("session_id"),
        "seconds": round(time.time() - start, 1),
    }


# ---------------------------------------------------------------- run
def load_tasks(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def select_tasks(tasks, args):
    if args.tasks:
        wanted = {int(x) for x in args.tasks.split(",")}
        tasks = [t for t in tasks if t["idx"] in wanted]
    if args.sample:
        tasks = sorted(random.Random(args.seed).sample(tasks, args.sample), key=lambda t: t["idx"])
    if args.limit:
        tasks = tasks[: args.limit]
    return tasks


def load_done(path, settings):
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            for k in RUN_KEYS:
                if row.get(k) != settings[k]:
                    sys.exit(f"{path} holds results with {k}={row.get(k)!r}; this run has {settings[k]!r}. Use another --output.")
            done.add((row["idx"], row.get("test_index")))
    return done


def make_jobs(tasks, mode, done):
    jobs = []
    for t in tasks:
        if mode == "grouped":
            if (t["idx"], None) not in done:
                jobs.append((t, None))
        else:
            jobs += [(t, i) for i in range(len(t["test"])) if (t["idx"], i) not in done]
    return jobs


class Runner:
    def __init__(self, args, settings):
        self.args = args
        self.settings = settings
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def run_job(self, task, test_index):
        if self.stop.is_set():
            return None
        prompt = build_prompt(task, self.args.mode, test_index)
        result = call_claude(self.args, prompt)
        if self.args.mode == "single":
            targets = [to_words(task["test"][test_index]["output"])]
            preds = [parse_single(result["text"])]
        else:
            targets = [to_words(t["output"]) for t in task["test"]]
            preds = parse_grouped(result["text"], len(targets))
        row = dict(self.settings)
        row.update({
            "idx": task["idx"],
            "test_index": test_index,
            "n_tests": len(task["test"]),
            "targets": targets,
            "preds": preds,
            "correct": [p is not None and p == t for p, t in zip(preds, targets)],
            "unparsed": sum(p is None for p in preds),
            "prompt": prompt,
            **result,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        with self.lock:
            with open(self.args.output, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        return row


def score(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not rows:
        print("no results yet")
        return
    per_task = {}
    for r in rows:
        d = per_task.setdefault(r["idx"], {})
        if r.get("test_index") is None:
            for i, c in enumerate(r["correct"]):
                d[i] = c
        else:
            d[r["test_index"]] = r["correct"][0]
    n_by_task = {r["idx"]: r["n_tests"] for r in rows}
    n_tests = max(n_by_task.values())
    complete = {k: v for k, v in per_task.items() if len(v) == n_by_task[k]}
    if not complete:
        print(f"{len(per_task)} tasks started, none complete yet")
        return
    raw = sum(sum(v.values()) / n_by_task[k] for k, v in complete.items()) / len(complete)
    task_acc = sum(all(v.values()) for v in complete.values()) / len(complete)
    out_tok = [r["usage"]["output_tokens"] for r in rows]
    unparsed = sum(r["unparsed"] for r in rows)
    turns = {r.get("num_turns") for r in rows}
    s = rows[0]
    print(f"{os.path.basename(path)}  mode={s['mode']}  model={s['model']}  effort={s['effort']}  data={s['data_file']}")
    print(f"tasks complete: {len(complete)} (of {len(per_task)} started)   calls: {len(rows)}")
    print(f"raw accuracy (mean per-task share of test outputs correct): {raw * 100:.1f}%")
    print(f"task accuracy (all {n_tests} test outputs correct):           {task_acc * 100:.1f}%")
    print(f"unparsed answers: {unparsed}   turns per call seen: {sorted(t for t in turns if t is not None)}")
    per_task_tok = sum(out_tok) / len(per_task)
    print(f"output tokens per call: mean {sum(out_tok) / len(out_tok):.0f}, max {max(out_tok)}; "
          f"per task {per_task_tok:.0f} (x100 tasks = ~{per_task_tok * 100 / 1e6:.2f}M output tokens)")
    print("reference: GPT-4 IO prompting (Qiu et al.) 61.7% raw / 0.0% task; humans about 80% (Lake et al., 2019)")


def main():
    p = argparse.ArgumentParser(description="Run MiniSCAN on Claude via Claude Code.")
    p.add_argument("--data", default=DEFAULT_DATA, help="task file (default data/scan.jsonl)")
    p.add_argument("--output", default=os.path.join(HERE, "results", "original_grouped.jsonl"))
    p.add_argument("--mode", default="grouped", choices=["grouped", "single"])
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--system_prompt", default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--timeout", type=int, default=1200, help="seconds per call")
    p.add_argument("--limit", type=int, default=0, help="only the first N tasks")
    p.add_argument("--sample", type=int, default=0, help="a random sample of N tasks (with --seed)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tasks", default="", help="comma-separated task idx values, e.g. 0,5,17")
    p.add_argument("--claude_bin", default="")
    p.add_argument("--dry_run", action="store_true", help="print the prompt(s) without calling the model")
    p.add_argument("--score", metavar="RESULTS", help="print a summary of a results file and exit")
    args = p.parse_args()

    if args.score:
        score(args.score)
        return

    tasks = select_tasks(load_tasks(args.data), args)
    if args.dry_run:
        for t in tasks[:2]:
            print(f"=== task {t['idx']} ({args.mode}) ===")
            print(build_prompt(t, args.mode, 0 if args.mode == "single" else None))
            print("--- expected:", [x["output"] for x in t["test"]])
        return

    args.claude_bin = find_claude(args.claude_bin)
    settings = {"mode": args.mode, "model": args.model, "effort": args.effort,
                "data_file": os.path.basename(args.data), "system_prompt": args.system_prompt}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    done = load_done(args.output, settings)
    jobs = make_jobs(tasks, args.mode, done)
    print(f"{len(tasks)} tasks, mode={args.mode}: {len(done)} calls already saved, {len(jobs)} to run "
          f"with {args.workers} workers -> {args.output}", flush=True)

    runner = Runner(args, settings)
    failed = finished = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(runner.run_job, t, i): (t["idx"], i) for t, i in jobs}
        for fut in as_completed(futures):
            key = futures[fut]
            try:
                row = fut.result()
                if row is None:
                    continue
                finished += 1
                ok = sum(row["correct"])
                print(f"[{finished}/{len(jobs)}] task {row['idx']}"
                      + (f" test {row['test_index']}" if row["test_index"] is not None else "")
                      + f": {ok}/{len(row['correct'])} correct, {row['usage']['output_tokens']} out tokens, "
                      f"{row['seconds']}s" + (f", {row['unparsed']} unparsed" if row["unparsed"] else ""), flush=True)
            except LimitReached as e:
                if not runner.stop.is_set():
                    print(f"\nUSAGE LIMIT: {e}\nStopping. Run the same command again once the limit resets; "
                          "saved calls are kept.", flush=True)
                runner.stop.set()
            except CallFailed as e:
                failed += 1
                print(f"task {key} failed (not saved, will be retried on rerun): {e}", flush=True)

    if failed:
        print(f"\n{failed} calls failed and were not saved; run the same command again to fill them in.")
    print()
    score(args.output)


if __name__ == "__main__":
    main()
