"""Run WCST-64 sessions against Claude (or a simulated agent) and save one JSON per run.

Examples:
    python run_wcst.py --variant standard --runs 25
    python run_wcst.py --variant relabelled --runs 25 --workers 4
    python run_wcst.py --variant standard --runs 5 --agent ideal   # offline dry run

Runs are keyed by seed, so re-running the same command skips finished runs and
only fills in missing ones. A seed gives the same card order in every variant, so
runs can be paired by seed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import wcst
from agents import SIMULATED_AGENTS

MODEL = "claude-opus-5-5"

# Removed from the CLI's environment, as in ../planning/run_claude.py: an API key would
# switch the CLI from the subscription to API billing, and the others mark a nested session.
CLAUDE_CODE_DROP_ENV = {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"}

# USD per million tokens for claude-opus-5-5 (cache write = 5-minute TTL, 1.25x input).
PRICES = {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00}


class Refused(Exception):
    pass


class ClaudeAgent:
    """Holds one append-only multi-turn conversation for a single WCST run."""

    def __init__(self, client, system: str, effort: str, max_tokens: int = 16000):
        self.client = client
        self.system = system
        self.effort = effort
        self.max_tokens = max_tokens
        self.messages: list = []
        self.log: list[dict] = []

    def __call__(self, user_text: str) -> str:
        self.messages.append({"role": "user", "content": user_text})
        start = time.time()
        response = self.client.messages.create(
            model=MODEL,
            max_tokens=self.max_tokens,
            system=self.system,
            messages=self.messages,
            # Opus 5.5 always thinks; effort is the only depth control. Summaries are
            # kept for qualitative analysis (e.g. does the model name the WCST?).
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},
        )
        if response.stop_reason == "refusal":
            raise Refused(getattr(response.stop_details, "category", None))

        # Append the full content (thinking blocks included) so history stays append-only.
        self.messages.append({"role": "assistant", "content": response.content})
        text = "".join(b.text for b in response.content if b.type == "text")
        thinking = "".join(b.thinking for b in response.content if b.type == "thinking")
        u = response.usage
        self.log.append({
            "user": user_text,
            "reply": text,
            "thinking_summary": thinking,
            "stop_reason": response.stop_reason,
            "request_id": response._request_id,
            "seconds": round(time.time() - start, 2),
            "usage": {
                "input": u.input_tokens,
                "output": u.output_tokens,
                "cache_read": u.cache_read_input_tokens or 0,
                "cache_write": u.cache_creation_input_tokens or 0,
            },
        })
        return text


def find_claude_cli() -> str:
    path = os.environ.get("CLAUDE_BIN") or shutil.which("claude")
    if not path:
        home = Path.home() / ".local" / "bin"
        path = next((str(p) for p in (home / "claude.exe", home / "claude") if p.exists()), None)
    if not path:
        raise SystemExit("claude CLI not found; install Claude Code or set CLAUDE_BIN")
    return path


class ClaudeCodeAgent:
    """Same conversation as ClaudeAgent, but sent through `claude -p` on a Claude subscription.

    Each trial is one headless CLI call that resumes the run's session. Built-in tools, MCP
    servers and settings files are switched off, the Claude Code system prompt is replaced by
    the task prompt, and the CLI runs in an empty folder so no CLAUDE.md is picked up.
    """

    def __init__(self, system: str, effort: str, cli: str, timeout: int = 600):
        self.system = system
        self.effort = effort
        self.cli = cli
        self.timeout = timeout
        self.session_id = str(uuid.uuid4())
        self.workdir = tempfile.mkdtemp(prefix="wcst_")
        self.log: list[dict] = []
        # Background requests are switched off or sent to Opus 5.5, and the advisor tool is
        # switched off. modelUsage is saved per trial to check this.
        self.env = {k: v for k, v in os.environ.items() if k not in CLAUDE_CODE_DROP_ENV}
        self.env.update({"CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1",
                         "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                         "ANTHROPIC_SMALL_FAST_MODEL": MODEL,
                         "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL})

    def __call__(self, user_text: str) -> str:
        cmd = [self.cli, "-p", user_text, "--output-format", "json", "--model", MODEL,
               "--system-prompt", self.system, "--tools", "", "--strict-mcp-config",
               "--setting-sources", "", "--safe-mode", "--effort", self.effort]
        cmd += ["--resume", self.session_id] if self.log else ["--session-id", self.session_id]
        start = time.time()
        proc = subprocess.run(cmd, cwd=self.workdir, capture_output=True, text=True,
                              encoding="utf-8", timeout=self.timeout, env=self.env)
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"claude CLI gave no JSON (exit {proc.returncode}): {proc.stderr[-500:]}")
        if out.get("stop_reason") == "refusal":
            raise Refused(out.get("result"))
        if out.get("is_error"):
            # Usually a login or usage-limit problem; the run is dropped and redone from scratch.
            raise RuntimeError(f"claude CLI error: {out.get('result')}")

        other = sorted(set(out.get("modelUsage", {})) - {MODEL})
        if other:
            # Drop the run (it is redone next time) rather than keep answers from another model.
            raise RuntimeError(f"claude CLI used other models: {other}")

        u = out.get("usage", {})
        self.log.append({
            "user": user_text,
            "reply": out.get("result", ""),
            "stop_reason": out.get("stop_reason"),
            "session_id": out.get("session_id"),
            "models": list(out.get("modelUsage", {})),
            "model_usage": {m: {k: v.get(k) for k in ("inputTokens", "outputTokens",
                                                      "cacheReadInputTokens", "thinkingTokens")}
                            for m, v in out.get("modelUsage", {}).items()},
            "seconds": round(time.time() - start, 2),
            "usage": {
                "input": u.get("input_tokens", 0),
                "output": u.get("output_tokens", 0),
                "cache_read": u.get("cache_read_input_tokens", 0),
                "cache_write": u.get("cache_creation_input_tokens", 0),
            },
            "thinking_tokens": u.get("output_tokens_details", {}).get("thinking_tokens"),
            "notional_cost_usd": out.get("total_cost_usd"),
        })
        return out.get("result", "")


def run_cost(log: list[dict]) -> float:
    return sum(entry["usage"][k] * PRICES[k] for entry in log for k in PRICES) / 1e6


def run_one(seed: int, args, out_dir: Path) -> str:
    path = out_dir / f"run_{seed:03d}.json"
    if path.exists():
        return f"seed {seed}: exists, skipped"
    variant = wcst.VARIANTS[args.variant]

    if args.agent == "claude" and args.backend == "cli":
        agent = ClaudeCodeAgent(variant.system_prompt, args.effort, find_claude_cli())
    elif args.agent == "claude":
        import anthropic
        agent = ClaudeAgent(anthropic.Anthropic(max_retries=6), variant.system_prompt, args.effort)
    else:
        agent = SIMULATED_AGENTS[args.agent](seed, variant.labels)

    try:
        result = wcst.run_session(agent, variant, seed, args.rule_order)
    except Refused as e:
        # A refused turn breaks the run; keep it out of the analysis but on record.
        path.with_suffix(".refused.json").write_text(
            json.dumps({"seed": seed, "category": str(e)}), encoding="utf-8")
        return f"seed {seed}: REFUSED ({e})"

    result["model"] = MODEL if args.agent == "claude" else f"simulated:{args.agent}"
    result["effort"] = args.effort if args.agent == "claude" else None
    if isinstance(agent, ClaudeAgent):
        result["backend"] = "api"
        result["transcript"] = agent.log
        result["cost_usd"] = round(run_cost(agent.log), 4)
    elif isinstance(agent, ClaudeCodeAgent):
        result["backend"] = "cli"
        result["transcript"] = agent.log
        result["models_seen"] = sorted({m for entry in agent.log for m in entry["models"]})
        shutil.rmtree(agent.workdir, ignore_errors=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1), encoding="utf-8")
    tmp.replace(path)
    m = result["metrics"]
    cost = f", ${result['cost_usd']:.2f}" if "cost_usd" in result else ""
    return (f"seed {seed}: TE={m['total_errors']} PE={m['perseverative_errors']} "
            f"CC={m['categories_completed']} invalid={m['invalid_responses']}{cost}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=sorted(wcst.VARIANTS), required=True)
    p.add_argument("--runs", type=int, default=25)
    p.add_argument("--seed-start", type=int, default=1)
    p.add_argument("--rule-order", choices=["fixed", "shuffled"], default=None,
                   help="default: fixed for standard, shuffled for relabelled")
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="medium")
    p.add_argument("--agent", choices=["claude", *SIMULATED_AGENTS], default="claude")
    p.add_argument("--backend", choices=["api", "cli"], default="api",
                   help="api: Anthropic API key (billed per token); cli: `claude -p` on your Claude subscription")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--suffix", default="",
                   help="extra tag for the condition folder, e.g. opusonly -> standard_medium_cli_opusonly")
    args = p.parse_args()

    tag = args.variant if args.agent == "claude" else f"{args.variant}_sim-{args.agent}"
    # The two backends are not mixed within one condition folder.
    suffix = "_cli" if args.backend == "cli" else ""
    if args.suffix:
        suffix += f"_{args.suffix}"
    out_dir = args.out / f"{tag}_{args.effort}{suffix}" if args.agent == "claude" else args.out / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = range(args.seed_start, args.seed_start + args.runs)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, s, args, out_dir): s for s in seeds}
        for f in as_completed(futures):
            try:
                print(f.result(), flush=True)
            except Exception as e:  # keep other runs going; the seed is retried next time
                print(f"seed {futures[f]}: FAILED {type(e).__name__}: {e}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
