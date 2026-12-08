"""Advisor chat: an LLM answers operator questions using the Advisor tools, and every answer must pass the evidence check.

    python -m agents.advisor.chat "Why is INC-0384 High risk and what should I do?"
    python -m agents.advisor.chat --as-of 2005-11-18T13:40:00Z "What is happening right now?"

Provider: any OpenAI-compatible chat API with tool calling. Default = Groq (key in env GROQ_API_KEY), model from env
LOGPULSE_LLM_MODEL (default below). The key is read from the environment only; it is never written to a file.

Loop (max_steps model turns):  model -> tool calls -> tool results -> ... -> final text -> check
  check = every log id / rack / node name is backed (agents.advisor.tools.check_answer, scoped to the ONE incident the answer
          names, if it names exactly one) + every incident id it names exists (and was decided by the replay clock).
  If the check fails, the problems go back to the model (max_fixes times). If it still fails, the answer is returned with
  verified = False and the problems listed, never silently.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime

from .tools import TOOLS, Context, call

GROQ_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "llama-3.3-70b-versatile"
INC_ID = re.compile(r"\bINC-[0-9A-Z]{1,8}\b")   # any incident-like id, so invented ones are caught too
MAX_TOOL_CHARS = 8000

SYSTEM = """You are the LogPulse Advisor for operators of an IBM Blue Gene/L supercomputer (BGL logs, 2005-2006).
Agents already did the analysis: Agent 2 detects anomalies, Agent 3 groups them into incidents (INC-xxxx), Agent 4 rates risk
(High / Med / Low = how likely the incident is to GROW; it ranks, it does not forecast), Agent 5 recommends actions with cited log lines.
Rules:
- Use the tools to look things up. Never invent incident ids, log ids (L-123), racks (R02) or node names; only cite what a tool returned.
- Cite log ids for factual claims about what happened. Keep answers short and practical: what is wrong, why it matters, what to do.
- Low risk means "handle later", never "ignore".
- If the tools do not have the answer, say so. Do not guess causes the logs do not show.
{clock}"""


def openai_tools() -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
            for t in TOOLS]


def api_key(env: str = "GROQ_API_KEY") -> str | None:
    k = os.environ.get(env)
    if k or sys.platform != "win32":
        return k
    try:                                   # set with [Environment]::SetEnvironmentVariable(..., "User") but app not restarted yet
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
            return winreg.QueryValueEx(h, env)[0]
    except OSError:
        return None


def make_client(base_url: str = GROQ_URL, env: str = "GROQ_API_KEY"):
    from openai import OpenAI
    key = api_key(env)
    if not key:
        raise RuntimeError(f"no API key: set the {env} environment variable")
    return OpenAI(base_url=base_url, api_key=key)


@dataclass
class Advisor:
    client: object
    ctx: Context = field(default_factory=Context)
    model: str = field(default_factory=lambda: os.environ.get("LOGPULSE_LLM_MODEL", DEFAULT_MODEL))
    max_steps: int = 8
    max_fixes: int = 2
    temperature: float = 0.1

    def _system(self) -> str:
        clock = (f"REPLAY: it is now {self.ctx.as_of:%Y-%m-%d %H:%M} UTC. The tools only know what was known then; speak in the "
                 "present tense about active incidents and never about what happens later.") if self.ctx.as_of else ""
        return SYSTEM.format(clock=clock)

    def check(self, text: str) -> list[str]:
        problems = []
        named = sorted(set(INC_ID.findall(text)))
        for i in named:
            if i not in self.ctx.incidents or not self.ctx.visible(i):
                problems.append(f"{i} is not a known incident" + (" at the replay clock" if self.ctx.as_of else ""))
        scope = named[0] if len(named) == 1 and not problems else None
        problems += call(self.ctx, "check_answer", {"text": text, **({"incident_id": scope} if scope else {})}).get("problems", [])
        return problems

    def ask(self, question: str, history: list | None = None) -> dict:
        messages = [{"role": "system", "content": self._system()}, *(history or []), {"role": "user", "content": question}]
        trace, fixes, problems = [], 0, []
        for step in range(self.max_steps):
            resp = self.client.chat.completions.create(model=self.model, messages=messages, tools=openai_tools(),
                                                       tool_choice="auto", temperature=self.temperature)
            msg = resp.choices[0].message
            calls = getattr(msg, "tool_calls", None) or []
            if calls:
                messages.append({"role": "assistant", "content": msg.content or "",
                                 "tool_calls": [{"id": c.id, "type": "function",
                                                 "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in calls]})
                for c in calls:
                    try:
                        args = json.loads(c.function.arguments or "{}")
                        out = call(self.ctx, c.function.name, args if isinstance(args, dict) else {})
                    except json.JSONDecodeError as e:
                        args, out = c.function.arguments, {"error": f"arguments are not valid JSON: {e}"}
                    trace.append({"tool": c.function.name, "args": args, "error": out.get("error")})
                    messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(out, default=str)[:MAX_TOOL_CHARS]})
                continue
            text = (msg.content or "").strip()
            problems = self.check(text)
            if not problems or fixes >= self.max_fixes:
                return {"answer": text, "verified": not problems, "problems": problems, "fixes": fixes, "steps": step + 1,
                        "tool_calls": trace, "model": self.model, "as_of": self.ctx.as_of.isoformat() if self.ctx.as_of else None}
            fixes += 1
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": "Your answer failed the evidence check:\n- " + "\n- ".join(problems)
                          + "\nFix it: use the tools and cite only ids, racks and nodes they returned. Reply with the corrected answer."}]
        return {"answer": "I could not finish within the step limit. Please narrow the question.", "verified": False,
                "problems": problems or ["step limit reached"], "fixes": fixes, "steps": self.max_steps, "tool_calls": trace,
                "model": self.model, "as_of": self.ctx.as_of.isoformat() if self.ctx.as_of else None}


def main():
    ap = argparse.ArgumentParser(description="Ask the LogPulse Advisor")
    ap.add_argument("question")
    ap.add_argument("--as-of", default=None, help="replay clock, e.g. 2005-11-18T13:40:00Z")
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    ctx = Context(as_of=datetime.fromisoformat(a.as_of.replace("Z", "+00:00")) if a.as_of else None)
    adv = Advisor(make_client(), ctx, **({"model": a.model} if a.model else {}))
    r = adv.ask(a.question)
    print(r["answer"])
    print(f"\n[{'verified' if r['verified'] else 'NOT verified: ' + '; '.join(r['problems'])}] "
          f"{len(r['tool_calls'])} tool calls, {r['fixes']} fixes, model {r['model']}")


if __name__ == "__main__":
    main()
