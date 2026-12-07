import json
import os
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace

from .base import AsyncBaseAgent

# Not in the original FANToM repository. Runs the model through Claude Code
# (`claude -p`) on a Claude subscription instead of the API, set up the same way
# as our ToMBench runs: empty working directory, no tools, no MCP servers, no
# advisor, medium effort.

DROP_ENV = {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"}
LOG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "results", "claude_code_calls.jsonl")


class ClaudeCodeAgent(AsyncBaseAgent):
    def __init__(self, kwargs: dict):
        super().__init__()
        self.args = SimpleNamespace(**kwargs)
        if not hasattr(self.args, 'effort'):
            self.args.effort = "medium"
        if not hasattr(self.args, 'timeout'):
            self.args.timeout = 600
        self.workdir = tempfile.mkdtemp(prefix="fantom_claude_code_")
        self.env = {k: v for k, v in os.environ.items() if k not in DROP_ENV}
        # Claude Code otherwise enables a server-side advisor tool (a second model
        # the answering model can consult), even with --tools "".
        self.env["CLAUDE_CODE_DISABLE_ADVISOR_TOOL"] = "1"
        self.lock = threading.Lock()
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    def call(self, prompt):
        # FANToM uses no system prompt, so Claude Code's own is replaced with an empty one.
        cmd = ["claude", "-p", prompt, "--output-format", "json", "--model", self.args.model,
               "--effort", self.args.effort, "--system-prompt", "", "--tools", "",
               "--strict-mcp-config", "--no-session-persistence"]
        try:
            proc = subprocess.run(cmd, cwd=self.workdir, env=self.env, capture_output=True,
                                  text=True, timeout=self.args.timeout)
            return json.loads(proc.stdout)
        except subprocess.TimeoutExpired:
            return {"is_error": True, "result": "timed out after {}s".format(self.args.timeout)}
        except json.JSONDecodeError:
            return {"is_error": True, "result": "exit {}: {}".format(proc.returncode, (proc.stderr or proc.stdout)[:300])}

    def generate(self, prompt, temperature=None, max_tokens=None):
        failures = 0
        while True:
            data = self.call(prompt)
            result = str(data.get("result"))
            if not data.get("is_error") and data.get("subtype") == "success":
                break
            if "hit your" in result and "limit" in result:
                # Usage limit: wait for it to reset instead of failing the question.
                print("usage limit reached ({}), waiting 10 minutes".format(result[:80]))
                time.sleep(600)
                continue
            failures += 1
            if failures >= 3:
                raise RuntimeError("claude -p failed: {}".format(result[:300]))
            time.sleep(30)
        self.log(prompt, data)
        return data

    def log(self, prompt, data):
        # Evidence that no tools ran (one turn, no web requests), plus token use.
        usage = data.get("usage") or {}
        row = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "question": prompt[-300:],
            "response": data.get("result"),
            "models": list((data.get("modelUsage") or {}).keys()),
            "input_tokens": usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0) + usage.get("cache_read_input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "cost_usd": data.get("total_cost_usd"),
            "num_turns": data.get("num_turns"),
            "web_requests": sum((usage.get("server_tool_use") or {}).values()),
            "permission_denials": len(data.get("permission_denials") or []),
        }
        with self.lock:
            with open(LOG_PATH, "a") as f:
                f.write(json.dumps(row) + "\n")

    def preprocess_input(self, text):
        return text

    def postprocess_output(self, output):
        return output.get("result") or ""
