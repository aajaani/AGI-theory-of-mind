import random
import statistics

import pytest

import wcst
from agents import SIMULATED_AGENTS, _parse_card


def run(agent_name, variant="standard", seeds=range(1, 41)):
    v = wcst.VARIANTS[variant]
    return [wcst.run_session(SIMULATED_AGENTS[agent_name](s, v.labels), v, s)["metrics"] for s in seeds]


def test_deck_is_all_64_combinations_and_seeded():
    deck = wcst.make_deck(random.Random(3))
    assert len(deck) == 64 and len(set(deck)) == 64
    assert deck == wcst.make_deck(random.Random(3))
    assert deck != wcst.make_deck(random.Random(4))


def test_rule_orders():
    assert wcst.make_rule_order("fixed", random.Random(1)) == [0, 1, 2, 0, 1, 2]
    shuffled = {tuple(wcst.make_rule_order("shuffled", random.Random(s))[:3]) for s in range(30)}
    assert len(shuffled) > 1 and all(sorted(o) == [0, 1, 2] for o in shuffled)


@pytest.mark.parametrize("text,pile", [("3", 3), ("Pile 2.", 2), (" 4\n", 4), ("I pick 1, no, 2", 2),
                                       ("5", None), ("", None), ("12", None)])
def test_parse_pile(text, pile):
    assert wcst.parse_pile(text) == pile


def test_rule_switches_after_ten_correct_and_scoring():
    # An oracle that knows the schedule (fixed order, switch every 10 trials) never errs.
    rules = wcst.make_rule_order("fixed", random.Random(7))
    trial = {"i": 0}

    def oracle(msg):
        card, _ = _parse_card(msg)
        rule = rules[min(trial["i"] // 10, 5)]
        trial["i"] += 1
        return str(card[rule] + 1)

    result = wcst.run_session(oracle, wcst.STANDARD, seed=7)
    m = result["metrics"]
    assert m["total_errors"] == 0
    assert m["categories_completed"] == 6
    assert m["trials_to_first_category"] == 10
    assert m["passes_threshold"]
    assert [t["rule"] for t in result["trials"][:30:10]] == [0, 1, 2]


def test_perseverative_error_definition():
    # Always sort by colour: first category completes, then every colour-only match is a PE.
    def colour_only(msg):
        card, _ = _parse_card(msg)
        return str(card[0] + 1)

    result = wcst.run_session(colour_only, wcst.STANDARD, seed=11)
    m = result["metrics"]
    assert m["categories_completed"] == 1
    assert m["perseverative_errors"] == m["total_errors"]
    errors_after_shift = [t for t in result["trials"] if not t["correct"]]
    assert all(t["prev_rule"] == 0 for t in errors_after_shift)


def test_invalid_reply_counts_as_error():
    result = wcst.run_session(lambda msg: "I am not sure.", wcst.STANDARD, seed=1)
    assert result["metrics"]["invalid_responses"] == 64
    assert result["metrics"]["total_errors"] == 64


def test_simulated_agents_bracket_the_threshold():
    rand = run("random")
    ideal = run("ideal")
    pers = run("perseverative")
    assert 40 < statistics.mean(m["total_errors"] for m in rand) < 56
    assert all(m["passes_threshold"] for m in ideal)
    assert statistics.mean(m["categories_completed"] for m in ideal) >= 5
    assert all(m["categories_completed"] <= 1 for m in pers)
    assert statistics.mean(m["perseverative_errors"] for m in pers) > 30


def test_relabelled_variant_has_same_difficulty_for_ideal_agent():
    std = [m["total_errors"] for m in run("ideal", "standard")]
    rel = [m["total_errors"] for m in run("ideal", "relabelled")]
    assert abs(statistics.mean(std) - statistics.mean(rel)) < 2


def test_relabelled_wording_avoids_wcst_vocabulary():
    v = wcst.RELABELLED
    text = v.system_prompt + " ".join(v.describe(c) for c in wcst.make_deck(random.Random(0)))
    text += v.feedback_correct + v.feedback_incorrect
    for word in ["card", "pile", "colour", "color", "shape", "red", "triangle", "star",
                 "circle", "cross", "Correct", "Incorrect", "Wisconsin", "sort"]:
        assert word.lower() not in text.lower(), word


def test_same_seed_gives_same_card_order_across_variants():
    a = wcst.run_session(SIMULATED_AGENTS["random"](5), wcst.STANDARD, 5)
    b = wcst.run_session(SIMULATED_AGENTS["random"](5), wcst.RELABELLED, 5)
    assert [t["card"] for t in a["trials"]] == [t["card"] for t in b["trials"]]


def test_claude_agent_keeps_full_history_and_costs():
    from types import SimpleNamespace as NS

    import run_wcst

    class FakeMessages:
        def __init__(self):
            self.calls = []

        def create(self, **kw):
            self.calls.append(kw)
            content = [NS(type="thinking", thinking="colour?", signature="sig"), NS(type="text", text="2")]
            usage = NS(input_tokens=100, output_tokens=50, cache_read_input_tokens=1000,
                       cache_creation_input_tokens=200)
            return NS(content=content, usage=usage, stop_reason="end_turn", stop_details=None,
                      _request_id="req_x")

    client = NS(messages=FakeMessages())
    agent = run_wcst.ClaudeAgent(client, wcst.STANDARD.system_prompt, effort="medium")
    result = wcst.run_session(agent, wcst.STANDARD, seed=2)
    calls = client.messages.calls
    assert len(calls) == 64 and len(result["trials"]) == 64
    assert calls[0]["model"] == "claude-opus-5-5"
    assert calls[0]["output_config"] == {"effort": "medium"}
    # History is append-only: request k carries 2k+1 messages, assistant turns keep thinking blocks.
    assert len(agent.messages) == 128
    assert agent.messages[1]["content"][0].type == "thinking"
    assert agent.log[1]["user"].startswith(("Correct.", "Incorrect."))
    per_turn = (100 * 4 + 50 * 20 + 1000 * 0.2 + 200 * 5) / 1e6
    assert abs(run_wcst.run_cost(agent.log) - 64 * per_turn) < 1e-9


def test_refusal_aborts_run():
    from types import SimpleNamespace as NS

    import run_wcst

    def create(**kw):
        return NS(stop_reason="refusal", stop_details=NS(category="other"), content=[])

    agent = run_wcst.ClaudeAgent(NS(messages=NS(create=create)), "sys", effort="low")
    with pytest.raises(run_wcst.Refused):
        wcst.run_session(agent, wcst.STANDARD, seed=1)


def test_claude_code_agent_resumes_one_session(monkeypatch):
    import json as _json
    from types import SimpleNamespace as NS

    import run_wcst

    calls = []

    def fake_run(cmd, **kw):
        calls.append((cmd, kw))
        out = {"type": "result", "is_error": False, "result": "3", "stop_reason": "end_turn",
               "session_id": "s", "modelUsage": {"claude-opus-5-5": {}},
               "usage": {"input_tokens": 40, "output_tokens": 5, "output_tokens_details": {"thinking_tokens": 2}}}
        return NS(stdout=_json.dumps(out), stderr="", returncode=0)

    monkeypatch.setattr(run_wcst.subprocess, "run", fake_run)
    agent = run_wcst.ClaudeCodeAgent(wcst.STANDARD.system_prompt, "low", cli="claude")
    result = wcst.run_session(agent, wcst.STANDARD, seed=3)
    assert len(calls) == 64 and len(result["trials"]) == 64
    first, second = calls[0][0], calls[1][0]
    assert first[first.index("--session-id") + 1] == agent.session_id and "--resume" not in first
    assert second[second.index("--resume") + 1] == agent.session_id
    assert first[first.index("--tools") + 1] == "" and first[first.index("--model") + 1] == "claude-opus-5-5"
    assert calls[0][1]["cwd"] == agent.workdir


def test_claude_code_agent_raises_on_cli_error(monkeypatch):
    import json as _json
    from types import SimpleNamespace as NS

    import run_wcst

    out = {"is_error": True, "result": "Not logged in · Please run /login"}
    monkeypatch.setattr(run_wcst.subprocess, "run",
                        lambda cmd, **kw: NS(stdout=_json.dumps(out), stderr="", returncode=1))
    agent = run_wcst.ClaudeCodeAgent("sys", "low", cli="claude")
    with pytest.raises(RuntimeError, match="Not logged in"):
        agent("Card 1: one red star")


# --- Abstract variant -------------------------------------------------------------

@pytest.mark.parametrize("text,pile", [("B", 2), ("Tray D.", 4), ("A large tile: C", 3), ("a", None),
                                       ("AB", None), ("2", None), ("I pick A, no, B", 2)])
def test_parse_letter_labels(text, pile):
    assert wcst.parse_pile(text, "ABCD") == pile


def test_abstract_wording_avoids_wcst_and_relabelled_vocabulary():
    v = wcst.ABSTRACT
    text = v.system_prompt + " ".join(v.describe(c) for c in wcst.make_deck(random.Random(0)))
    text = (text + v.feedback_correct + v.feedback_incorrect).lower()
    banned = ["card", "pile", "colour", "color", "shape", "number", "red", "green", "yellow", "blue",
              "triangle", "star", "circle", "cross", "correct", "wisconsin", "sort",
              "crate", "bay", "oak", "steel", "glass", "clay", "anchor", "bell", "key", "leaf",
              "right", "wrong", "one", "two", "three", "four"]
    for word in banned:
        assert word not in text, word
    # Size, not count: no digit can line up with the tray names.
    assert not any(ch in "1234" for ch in v.system_prompt)


def test_abstract_run_lengths_vary_and_are_followed():
    lengths = {tuple(wcst.run_session(lambda m: "A", wcst.ABSTRACT, s)["run_lengths"]) for s in range(20)}
    assert len(lengths) > 1 and all(8 <= n <= 12 for ls in lengths for n in ls)

    # An oracle that knows the schedule never errs, and categories follow the drawn lengths.
    for seed in (3, 9):
        probe = wcst.run_session(lambda m: "A", wcst.ABSTRACT, seed)
        rules = [wcst.ABSTRACT.dims.index(r) for r in probe["rules"]]
        bounds = [sum(probe["run_lengths"][:k + 1]) for k in range(len(rules))]
        trial = {"i": 0}

        def oracle(msg):
            card, _ = _parse_card(msg)
            cat = next(k for k, b in enumerate(bounds) if trial["i"] < b)
            trial["i"] += 1
            return "ABCD"[card[rules[cat]]]

        m = wcst.run_session(oracle, wcst.ABSTRACT, seed)["metrics"]
        assert m["total_errors"] == 0
        assert m["trials_to_first_category"] == probe["run_lengths"][0]
        assert m["categories_completed"] == sum(b <= 64 for b in bounds)


def test_abstract_matches_relabelled_card_and_rule_order():
    a = wcst.run_session(SIMULATED_AGENTS["random"](5, "ABCD"), wcst.ABSTRACT, 5)
    b = wcst.run_session(SIMULATED_AGENTS["random"](5), wcst.RELABELLED, 5)
    assert [t["card"] for t in a["trials"]] == [t["card"] for t in b["trials"]]
    assert [t["rule"] for t in a["trials"][:8]] == [t["rule"] for t in b["trials"][:8]]


def test_abstract_difficulty_for_simulated_agents():
    std = [m["total_errors"] for m in run("ideal", "standard")]
    ab = run("ideal", "abstract")
    assert all(m["passes_threshold"] for m in ab)
    assert abs(statistics.mean(std) - statistics.mean(m["total_errors"] for m in ab)) < 2
    assert 40 < statistics.mean(m["total_errors"] for m in run("random", "abstract")) < 56


def test_claude_code_agent_pins_models_and_rejects_others(monkeypatch):
    import json as _json
    from types import SimpleNamespace as NS

    import run_wcst

    seen = {}

    def fake_run(cmd, **kw):
        seen.update(kw["env"])
        out = {"is_error": False, "result": "B", "stop_reason": "end_turn",
               "modelUsage": {"claude-opus-5-5": {}, "claude-haiku-5-5": {}}, "usage": {}}
        return NS(stdout=_json.dumps(out), stderr="", returncode=0)

    monkeypatch.setattr(run_wcst.subprocess, "run", fake_run)
    agent = run_wcst.ClaudeCodeAgent("sys", "medium", cli="claude")
    with pytest.raises(RuntimeError, match="other models"):
        agent("Tile 1: tiny striped hexagon tile")
    assert seen["ANTHROPIC_SMALL_FAST_MODEL"] == "claude-opus-5-5"
    assert seen["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "claude-opus-5-5"
    assert seen["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert seen["CLAUDE_CODE_DISABLE_ADVISOR_TOOL"] == "1"
    assert "ANTHROPIC_API_KEY" not in seen
