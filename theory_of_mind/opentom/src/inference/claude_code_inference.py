import json
import os
import subprocess
import tempfile
import time

# Not in the original OpenToM repository. Runs the model through Claude Code
# (`claude -p`) on a Claude subscription instead of the API, set up the same way
# as our ToMBench and FANToM runs: empty working directory, no tools, no MCP
# servers, no advisor, medium effort. The system prompt of the OpenToM chat
# prompt replaces Claude Code's own system prompt.

DROP_ENV = {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"}
LOG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "data", "results", "claude_code_calls.jsonl")


class ClaudeCodeInference():

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", timeout: int = 600) -> None:
        self.model = model
        self.effort = effort
        self.timeout = timeout
        self.workdir = tempfile.mkdtemp(prefix="opentom_claude_code_")
        self.env = {k: v for k, v in os.environ.items() if k not in DROP_ENV}
        # Claude Code otherwise enables a server-side advisor tool (a second model
        # the answering model can consult), even with --tools "".
        self.env["CLAUDE_CODE_DISABLE_ADVISOR_TOOL"] = "1"
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    def call(self, system_prompt: str, user_prompt: str) -> dict:
        cmd = ["claude", "-p", user_prompt, "--output-format", "json", "--model", self.model,
               "--effort", self.effort, "--system-prompt", system_prompt, "--tools", "",
               "--strict-mcp-config", "--no-session-persistence"]
        try:
            proc = subprocess.run(cmd, cwd=self.workdir, env=self.env, capture_output=True,
                                  text=True, timeout=self.timeout)
            return json.loads(proc.stdout)
        except subprocess.TimeoutExpired:
            return {"is_error": True, "result": "timed out after {}s".format(self.timeout)}
        except json.JSONDecodeError:
            return {"is_error": True, "result": "exit {}: {}".format(proc.returncode, (proc.stderr or proc.stdout)[:300])}

    def inference(self, prompt: list, temperature: float = 1.0, max_tokens: int = 1024) -> str:
        # Claude Code has no temperature or max_tokens settings, so those are ignored.
        system_prompt = "\n".join(m["content"] for m in prompt if m["role"] == "system")
        user_prompt = prompt[-1]["content"]
        failures = 0
        while True:
            data = self.call(system_prompt, user_prompt)
            result = str(data.get("result"))
            if not data.get("is_error") and data.get("subtype") == "success":
                break
            if "hit your" in result and "limit" in result:
                # Usage limit: wait for it to reset instead of failing the question.
                print("usage limit reached ({}), waiting 10 minutes".format(result[:80]), flush=True)
                time.sleep(600)
                continue
            failures += 1
            if failures >= 3:
                # The runner catches every exception and would save the error as the
                # answer, so the run is stopped instead. Restarting it continues
                # from the last saved story.
                print("claude -p failed 3 times, stopping: {}".format(result[:300]), flush=True)
                os._exit(1)
            time.sleep(30)
        self.log(user_prompt, data)
        return data.get("result") or ""

    def log(self, prompt: str, data: dict) -> None:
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
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(row) + "\n")
