"""Check every Python rule in list_function_rules.py against all known examples.

Known examples per task: the 32 in BIG-bench (bigbench/tasks.json) plus the 16 in
Qiu et al.'s data/list_function.jsonl (8 seen + 8 test). For each task, the first
candidate function that reproduces every example is accepted.

Writes bigbench/validated_rules.json: task number -> index of the accepted candidate
(or null if none fits), and prints the tasks that failed with their first mismatch.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from list_function_rules import RULES  # noqa: E402


def as_list(s):
    return json.loads(s) if isinstance(s, str) else s


def load_examples():
    bb = json.load(open(os.path.join(HERE, "bigbench", "tasks.json")))
    qiu = [json.loads(l) for l in open(os.path.join(HERE, "data", "list_function.jsonl"))]
    ex = {}
    for n in range(1, 251):
        pairs = [(as_list(e["input"]), as_list(e["target"])) for e in bb[f"c{n:03d}"]["examples"]]
        t = qiu[n - 1]
        assert t["idx"] == n - 1
        pairs += [(as_list(e["input"]), as_list(e["output"])) for e in t["train"] + t["test"]]
        ex[n] = pairs
    return ex


def check(f, pairs):
    for x, y in pairs:
        try:
            got = f(list(x))
        except Exception as e:  # noqa: BLE001
            return False, (x, y, f"error: {type(e).__name__}: {e}")
        if got != y:
            return False, (x, y, got)
    return True, None


def main():
    ex = load_examples()
    accepted, failed = {}, {}
    for n in range(1, 251):
        cands = RULES.get(n, [])
        accepted[n] = None
        first_fail = "no candidate written"
        for i, f in enumerate(cands):
            ok, info = check(f, ex[n])
            if ok:
                accepted[n] = i
                break
            if i == 0 or first_fail == "no candidate written":
                first_fail = info
        if accepted[n] is None:
            failed[n] = first_fail
    json.dump(accepted, open(os.path.join(HERE, "bigbench", "validated_rules.json"), "w"), indent=0)
    ok = sum(v is not None for v in accepted.values())
    print(f"{ok}/250 rules reproduce all of their known examples (32 BIG-bench + 16 Qiu et al.)")
    for n, info in failed.items():
        print(f"  c{n:03d} FAILED: input {info[0] if isinstance(info, tuple) else ''} "
              f"expected {info[1] if isinstance(info, tuple) else ''} got {info[2] if isinstance(info, tuple) else info}")


if __name__ == "__main__":
    main()
