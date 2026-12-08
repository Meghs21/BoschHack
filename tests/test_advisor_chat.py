"""Advisor chat loop with a scripted fake model (no network, no key). Uses the planted world of test_advisor.py."""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from agents.advisor import chat
from agents.advisor.chat import Advisor, openai_tools
from tests.test_advisor import at, ctx  # noqa: F401  (fixture)


def tool_msg(*calls):
    return NS(content="", tool_calls=[NS(id=f"c{i}", function=NS(name=n, arguments=a if isinstance(a, str) else json.dumps(a)))
                                       for i, (n, a) in enumerate(calls)])


def text_msg(t):
    return NS(content=t, tool_calls=None)


class Fake:
    """Returns the scripted messages in order and records what the model was sent."""
    def __init__(self, *script):
        self.script, self.sent = list(script), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.sent.append(kw)
        return NS(choices=[NS(message=self.script.pop(0))])


def test_tool_schema_conversion():
    t = openai_tools()
    assert all(x["type"] == "function" and set(x["function"]) == {"name", "description", "parameters"} for x in t)


def test_tools_run_and_answer_verified(ctx):
    f = Fake(tool_msg(("get_incident", {"incident_id": "INC-A"})),
             text_msg("INC-A: machine check on R01-M0-N1-C:J13-U01 (L-1) before the job abort (L-3). Drain the node."))
    r = Advisor(f, ctx).ask("what is INC-A?")
    assert r["verified"] and r["fixes"] == 0 and r["tool_calls"] == [{"tool": "get_incident", "args": {"incident_id": "INC-A"}, "error": None}]
    second = f.sent[1]["messages"]
    tool_reply = [m for m in second if m["role"] == "tool"][0]
    assert json.loads(tool_reply["content"])["incident_id"] == "INC-A"          # the tool result reached the model
    assert f.sent[0]["tools"] == openai_tools() and f.sent[0]["temperature"] <= 0.2


def test_bad_answer_is_sent_back_and_fixed(ctx):
    f = Fake(text_msg("INC-A failed on R07 (L-404)."), text_msg("INC-A started with a machine check on R01 (L-1)."))
    r = Advisor(f, ctx).ask("what happened?")
    assert r["verified"] and r["fixes"] == 1
    feedback = f.sent[1]["messages"][-1]["content"]
    assert "L-404 does not exist" in feedback and "rack R07" in feedback


def test_still_bad_after_max_fixes_is_flagged_not_hidden(ctx):
    f = Fake(*[text_msg("See INC-Z and L-404.")] * 3)
    r = Advisor(f, ctx, max_fixes=2).ask("?")
    assert not r["verified"] and r["fixes"] == 2 and any("INC-Z is not a known incident" in p for p in r["problems"])
    assert r["answer"] == "See INC-Z and L-404."


def test_replay_clock_reaches_model_and_tools(ctx):
    ctx.as_of = at(10, 6)
    f = Fake(tool_msg(("get_incident", {"incident_id": "INC-A"})), text_msg("INC-A is Med on R01 so far (L-1)."))
    r = Advisor(f, ctx).ask("status?")
    assert "2005-11-18 10:06" in f.sent[0]["messages"][0]["content"]
    sent = json.loads([m for m in f.sent[1]["messages"] if m["role"] == "tool"][0]["content"])
    assert sent["risk_now"] == "Med" and sent["active"] and r["verified"]
    f = Fake(text_msg("INC-C will happen at noon."))                            # an incident from the future
    assert not Advisor(f, ctx, max_fixes=0).ask("?")["verified"]


def test_tool_errors_and_bad_json_go_back_to_the_model(ctx):
    f = Fake(tool_msg(("nope", {}), ("get_incident", "{not json")), text_msg("I could not find that."))
    r = Advisor(f, ctx).ask("?")
    msgs = [m for m in f.sent[1]["messages"] if m["role"] == "tool"]
    assert "unknown tool" in msgs[0]["content"] and "not valid JSON" in msgs[1]["content"]
    assert r["verified"] and [t["error"] is not None for t in r["tool_calls"]] == [True, True]


def test_step_limit(ctx):
    f = Fake(*[tool_msg(("get_metrics", {}))] * 3)
    r = Advisor(f, ctx, max_steps=3).ask("?")
    assert not r["verified"] and "step limit" in r["problems"][0] and len(r["tool_calls"]) == 3


def test_tool_output_is_bounded(ctx, monkeypatch):
    monkeypatch.setattr(chat, "MAX_TOOL_CHARS", 50)
    f = Fake(tool_msg(("list_incidents", {})), text_msg("ok"))
    Advisor(f, ctx).ask("?")
    assert all(len(m["content"]) <= 50 for m in f.sent[1]["messages"] if m["role"] == "tool")


def test_key_only_from_environment(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-not-a-real-key")
    assert chat.api_key() == "test-not-a-real-key"
    src = open(chat.__file__, encoding="utf-8").read()
    assert "gsk_" not in src


def test_numbers_must_come_from_tools(ctx):
    from agents.advisor.chat import unbacked_numbers
    seen = {0.37, 64.0, 519.0, 2336.0}
    assert unbacked_numbers("37% escalated, 64 racks, 519 lines, 2,336 cited, 3 hints", seen) == []      # fraction -> %, comma
    assert unbacked_numbers("about 35% chance, 120 racks", seen) == ["120", "35%"]
    assert unbacked_numbers("L-4221898 on R77-M0-NC-I:J18-U11 at 2005-11-18T13:34:57Z, 13:40, T341, 172.16.96.116:59217", set()) == []
    tool = json.dumps({"incident_id": "INC-A", "n_racks": 2})
    f = Fake(tool_msg(("get_incident", {"incident_id": "INC-A"})), text_msg("INC-A has a 35% chance of growing (L-1)."),
             text_msg("INC-A is on 2 racks (L-1)."))
    r = Advisor(f, ctx).ask("what is INC-A?")
    assert r["verified"] and r["fixes"] == 1 and "35%" in f.sent[2]["messages"][-1]["content"]


def test_unicode_hyphens_cannot_hide_ids(ctx):
    f = Fake(text_msg("See INC‑Z and L‑1 on R01."))                          # non-breaking hyphens
    r = Advisor(f, ctx, max_fixes=0).ask("?")
    assert not r["verified"] and any("INC-Z is not a known incident" in p for p in r["problems"])
    assert "INC-Z" in r["answer"] and "‑" not in r["answer"]
