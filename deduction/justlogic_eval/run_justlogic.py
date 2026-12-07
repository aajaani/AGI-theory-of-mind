"""
Evaluate Claude (through the Claude Code CLI) on fresh JustLogic items, using the paper's prompts.

Modes
    main  JustLogic/eval/prompt_3_shot_cot_w_depth.txt  (paragraph + statement; 3-shot CoT, the
          prompt the authors' eval/get_completions.py uses for their reported results)
    pki   JustLogic/pki_eval/prompt.txt  (statement only, model told to use its own knowledge)

The prompt files are read as-is and filled with str.format exactly like the authors' scripts.
Each call runs `claude -p` from a fresh empty temp dir with no tools and a neutral system prompt;
the prompt goes on stdin. The model only ever sees the filled prompt (never label, arg, depth...).

Usage (from deduction/):
    python justlogic_eval/run_justlogic.py --mode main --data justlogic_eval/data/items.jsonl \
        --out justlogic_eval/results/main.jsonl
    python justlogic_eval/run_justlogic.py --mode pki --data justlogic_eval/data/pki_items.jsonl \
        --out justlogic_eval/results/pki.jsonl

Re-running the same command resumes (ids already in --out are skipped). Standard library only.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "JustLogic"
PROMPT_FILES = {
    "main": REPO / "eval" / "prompt_3_shot_cot_w_depth.txt",
    "pki": REPO / "pki_eval" / "prompt.txt",
}
SYSTEM_PROMPT = "You are a helpful assistant."  # neutral; the paper sent no system prompt
LABELS = ("True", "False", "Uncertain")


def load_template(mode):
    # Same as the authors' get_prompt()/get_template(): read the file, use it as a format string.
    return PROMPT_FILES[mode].read_text(encoding="utf-8")


def build_prompt(template, mode, item):
    if mode == "main":  # eval/get_completions.py
        return template.format(PARAGRAPH=item["paragraph"], STATEMENT=item["question"])
    return template.format(QUESTION=item["question"])  # pki_eval/get_completions.py


def _norm(word):
    return {"true": "True", "false": "False", "uncertain": "Uncertain"}.get(word.lower())


def parse_answer(text, mode):
    """Strict parse of the answer format the paper's prompt asks for; None if not found.
    main: the few-shot examples end with 'Therefore, the final answer is TRUE/FALSE/UNCERTAIN.'
    pki:  the prompt says 'Your answer MUST end with "Answer: True/False/Uncertain"'."""
    if mode == "main":
        m = re.findall(r"final answer is\W*(TRUE|FALSE|UNCERTAIN)\b", text, flags=re.I)
    else:
        m = re.findall(r"Answer\s*[:：]\W*(TRUE|FALSE|UNCERTAIN)\b", text, flags=re.I)
    if m:
        return _norm(m[-1])
    words = re.findall(r"[A-Za-z]+", text)  # fallback: the reply's last word is a label
    return _norm(words[-1]) if words and _norm(words[-1]) else None


def parse_answer_authors(text, mode):
    """The authors' own (lenient) rule, kept for comparison only.
    main (eval/get_completions.py): look at the last whitespace token.
    pki  (pki_eval/get_completions.py): search the whole message.
    Both default to Uncertain when nothing matches."""
    s = text.split()[-1] if (mode == "main" and text.split()) else text
    if "TRUE" in s or "True" in s:
        return "True"
    if "FALSE" in s or "False" in s:
        return "False"
    return "Uncertain"


def ask_claude(claude_bin, prompt, model, effort):
    cmd = [claude_bin, "-p", "--model", model]
    if effort:
        cmd += ["--effort", effort]
    cmd += ["--output-format", "json", "--tools", "", "--safe-mode",
            "--no-session-persistence", "--system-prompt", SYSTEM_PROMPT]
    with tempfile.TemporaryDirectory(prefix="justlogic_empty_") as workdir:
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", cwd=workdir, timeout=1800)
    try:
        out = json.loads(r.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"Claude Code failed (exit {r.returncode}):\n{r.stdout}\n{r.stderr}")
    if out.get("is_error"):
        raise RuntimeError(f"Claude Code returned an error: {out.get('result')}")
    u = out.get("usage") or {}
    usage = {
        "input_tokens": u.get("input_tokens", 0) or 0,
        "output_tokens": u.get("output_tokens", 0) or 0,
        "cache_read_tokens": u.get("cache_read_input_tokens", 0) or 0,
        "cache_write_tokens": u.get("cache_creation_input_tokens", 0) or 0,
        "total_cost_usd": out.get("total_cost_usd", 0) or 0,
        "duration_s": round((out.get("duration_ms", 0) or 0) / 1000, 1),
    }
    models = list((out.get("modelUsage") or {}).keys())
    return out.get("result", "") or "", usage, models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["main", "pki"], required=True)
    ap.add_argument("--data", required=True, help="items.jsonl or pki_items.jsonl")
    ap.add_argument("--n", type=int, default=0, help="only the first n items (0 = all)")
    ap.add_argument("--out", required=True, help="results .jsonl (appended; resumable)")
    ap.add_argument("--model", default="opus")
    ap.add_argument("--effort", default="", help="low/medium/high/xhigh/max; empty = CLI default")
    ap.add_argument("--keep-replies", action="store_true",
                    help="also store prompt and full reply for every item (for inspection)")
    args = ap.parse_args()

    claude_bin = shutil.which("claude")
    if not claude_bin:
        sys.exit("Could not find 'claude' on PATH.")

    template = load_template(args.mode)
    tmpl_sha = hashlib.sha256(PROMPT_FILES[args.mode].read_bytes()).hexdigest()[:12]
    items = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    if args.n:
        items = items[: args.n]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for l in out_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                done.add(json.loads(l)["id"])
    todo = [it for it in items if it["id"] not in done]
    print(f"mode={args.mode} prompt={PROMPT_FILES[args.mode].relative_to(REPO.parent)} "
          f"(sha256 {tmpl_sha}) model={args.model} effort={args.effort or 'default'}")
    print(f"{len(items)} items selected, {len(done & {i['id'] for i in items})} already done, "
          f"{len(todo)} to run.")

    n_ok = 0
    with out_path.open("a", encoding="utf-8") as f:
        for k, it in enumerate(todo, 1):
            prompt = build_prompt(template, args.mode, it)
            try:
                reply, usage, models = ask_claude(claude_bin, prompt, args.model, args.effort)
            except Exception as e:
                print(f"\nStopped at item {it['id']}: {e}\n"
                      "Progress is saved. To resume, run the same command again.")
                break
            pred = parse_answer(reply, args.mode)
            rec = {
                "id": it["id"], "depth": it["depth"], "arg": it["arg"],
                "gold": it["label"], "pred": pred, "correct": pred == it["label"],
                "pred_authors_rule": parse_answer_authors(reply, args.mode),
                "mode": args.mode, "model": args.model, "model_ids": models,
                "effort": args.effort or "default",
                "prompt_file": PROMPT_FILES[args.mode].name, "prompt_sha256": tmpl_sha,
                "usage": usage,
            }
            if pred is None or args.keep_replies:
                rec["raw"] = reply
            if args.keep_replies:
                rec["prompt"] = prompt
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_ok += rec["correct"]
            print(f"[{len(done) + k:3d}/{len(items)}] {'OK ' if rec['correct'] else 'X  '} "
                  f"{it['id']} d={it['depth']} pred={pred} gold={it['label']}  "
                  f"out_tok={usage['output_tokens']:,} ${usage['total_cost_usd']:.3f} "
                  f"{usage['duration_s']}s")


if __name__ == "__main__":
    main()
