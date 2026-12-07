"""The safe defaults in safety.py: AI disclosure, recording consent, the blocklist and the daily cap. No call made.

uv run checks/safety_check.py
  -> one line per check, then "SAFETY OK" with exit 0, or "SAFETY BROKEN (...)" with exit 1.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import _helpers  # noqa: F401

from dolbila import safety

SETTINGS = ("DOLBILA_DISCLOSE_AI", "DOLBILA_DISCLOSURE", "DOLBILA_RECORD", "DOLBILA_RECORDING_CONSENT", "DOLBILA_ALLOW_PREMIUM",
            "DOLBILA_BLOCKLIST", "DOLBILA_MAX_CALLS_PER_DAY")
for k in SETTINGS:
    os.environ.pop(k, None)  # the defaults are what is checked first
failed: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail and not ok else ''}")
    if not ok:
        failed.append(name)


def env(**kw: str) -> None:
    for k, v in kw.items():
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


# --- AI disclosure ------------------------------------------------------------------------------------
check("no AI opening line by default", not safety.disclose_ai())
check("  ... but the dispatch can turn it on for one call", safety.disclose_ai({"disclose_ai": True}))
line = safety.disclosure("Alex Morgan")
check("default wording names the owner", line == "I'm an AI assistant calling for Alex Morgan", line)
line = safety.disclosure("Alex Morgan", again=True)
check("a second call the same day says 'calling back'", line == "I'm an AI assistant calling back for Alex Morgan", line)
env(DOLBILA_DISCLOSURE="Hi, this is an automated assistant calling for {owner}.")
line = safety.disclosure("Alex")
check("custom wording, trailing period dropped", line == "Hi, this is an automated assistant calling for Alex", line)
env(DOLBILA_DISCLOSURE=None, DOLBILA_DISCLOSE_AI="off")
check("DOLBILA_DISCLOSE_AI=off keeps the opening line off", not safety.disclose_ai())
env(DOLBILA_DISCLOSE_AI="on")
check("DOLBILA_DISCLOSE_AI=on turns the opening line on", safety.disclose_ai())
check("  ... and can never turn it off", safety.disclose_ai({"disclose_ai": False}))
env(DOLBILA_DISCLOSE_AI=None)

# --- recording ----------------------------------------------------------------------------------------
check("recording off by default", not safety.record() and safety.recording_settings() == {})
env(DOLBILA_RECORD="on")
check("DOLBILA_RECORD=on records and announces it", safety.record() and safety.recording_settings() == {"recording": True})
env(DOLBILA_RECORDING_CONSENT="obtained")
check("  ... consent obtained another way: nothing announced", safety.recording_settings() == {})
env(DOLBILA_RECORDING_CONSENT="announce")
check("  ... announce, spelled out", safety.recording_settings() == {"recording": True})
check("  ... a call that isn't recorded announces nothing", safety.recording_settings(False) == {})
env(DOLBILA_RECORD=None, DOLBILA_RECORDING_CONSENT=None)
check("an explicitly recorded call announces it even with DOLBILA_RECORD off",
      safety.recording_settings(True) == {"recording": True})

# --- blocklist ----------------------------------------------------------------------------------------
for n in ("911", "+1911", "+1 (911)", "112", "988", "+1988", "999", "000", "116123"):
    check(f"emergency or crisis number refused: {n}", "emergency" in safety.blocked(n), safety.blocked(n))
for n in ("+44 999", "+44 112", "+33 112", "+61 000", "+372 112"):
    check(f"emergency number behind a country code refused: {n}", "emergency" in safety.blocked(n), safety.blocked(n))
for n in ("+1 555 555 0142", "+44 7700 900123", "+1 555 911 0142"):
    check(f"an ordinary number is not mistaken for one: {n}", safety.blocked(n) == "", safety.blocked(n))
check("no number refused", safety.blocked("") != "" and safety.blocked("call me") != "")
for n in ("+1 900 555 0142", "+44 909 879 0000", "+881 6 1234 5678"):
    check(f"premium or satellite refused by default: {n}", "premium" in safety.blocked(n), safety.blocked(n))
env(DOLBILA_ALLOW_PREMIUM="on")
check("  ... allowed with DOLBILA_ALLOW_PREMIUM=on", safety.blocked("+1 900 555 0142") == "")
check("  ... emergency numbers still refused", safety.blocked("911") != "")
env(DOLBILA_ALLOW_PREMIUM=None)
for n in ("+1 (555) 555-0142", "+447700900123", "15555550199"):
    check(f"an ordinary number is allowed: {n}", safety.blocked(n) == "", safety.blocked(n))
env(DOLBILA_BLOCKLIST="+1 555 555 0150, +44770090")
check("DOLBILA_BLOCKLIST: a listed number", "blocklist" in safety.blocked("+15555550150"))
check("  ... a listed prefix", "blocklist" in safety.blocked("+447700900123"))
check("  ... others still allowed", safety.blocked("+15555550142") == "")
env(DOLBILA_BLOCKLIST=None)

# --- calls per day ------------------------------------------------------------------------------------
data = Path(tempfile.mkdtemp(prefix="dolbila-safety-"))
check("default cap is 20", safety.max_per_day() == 20)
check("nothing counted yet", safety.calls_today(data) == 0 and safety.over_cap(data) == "")
for _ in range(20):
    safety.count_call(data)
check("20 calls counted", safety.calls_today(data) == 20)
check("the 21st is refused", "limit of 20" in safety.over_cap(data) and safety.refuse("+15555550142", data) != "")
env(DOLBILA_MAX_CALLS_PER_DAY="25")
check("a custom cap", safety.max_per_day() == 25 and safety.over_cap(data) == "")
env(DOLBILA_MAX_CALLS_PER_DAY="0")
check("0 means no cap", safety.max_per_day() == 0 and safety.over_cap(data) == "")
env(DOLBILA_MAX_CALLS_PER_DAY="lots")
check("a setting that isn't a number falls back to 20", safety.max_per_day() == 20)
env(DOLBILA_MAX_CALLS_PER_DAY="2")
counter = data / "calls" / "calls-per-day.json"
counter.write_text(json.dumps({"1999-01-01": 7}))
check("yesterday's count doesn't count today", safety.calls_today(data) == 0 and safety.over_cap(data) == "")
check("  ... and the first call today starts at 1 and drops the old day",
      safety.count_call(data) == 1 and list(json.loads(counter.read_text())) != ["1999-01-01"])
env(DOLBILA_MAX_CALLS_PER_DAY=None)
check("refuse: an ordinary number under the cap is fine", safety.refuse("+15555550142", data) == "")
check("refuse: the blocklist wins", safety.refuse("911", data) != "")

print("SAFETY OK" if not failed else f"SAFETY BROKEN ({', '.join(failed)})")
sys.exit(1 if failed else 0)
