"""Checks what the agent knows when someone rings the owner's number back. Places no call, sends nothing.

    uv run checks/inbound_check.py
      -> one line per check, then "INBOUND OK" with exit 0, or "INBOUND BROKEN (...)" with exit 1.

A dealer ringing back from a salesperson's cell or texting line must not find an agent that knows nothing
about the errand. This checks that agent.inbound_meta matches a caller by the number we called, by the texts
it sent, or offers the latest errands to pick from; that a stranger never rings the owner; and that the
owner_for_number hook decides whose line was rung.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timedelta

import _helpers  # noqa: F401

OURS, DEALER, TEXTLINE, CELL = "+15555550100", "+15555550142", "+15555550143", "+15555550144"
SPARE = "+447700900123"  # a second number this install calls from
os.environ.update({"TELNYX_NUMBER": OURS, "EU_CALLER_ID": SPARE, "OWNER_NAME": "Alex",
                   "OWNER_PHONE": "+15555550199", "OWNER_PRONOUNS": "he"})
os.environ.pop("ZADARMA_CALLER_ID", None)

from dolbila import agent, hooks, privacy  # noqa: E402

CALLS = agent.CALLS_DIR
failed: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        failed.append(what.strip(" ."))


class Leg:
    def __init__(self, frm: str, to: str = OURS):
        self.attributes = {"sip.phoneNumber": frm, "sip.trunkPhoneNumber": to}


def live(room: str, to: str, title: str, ago_s: float, **kw) -> None:
    d = CALLS / "live"
    d.mkdir(parents=True, exist_ok=True)
    started = (datetime.now() - timedelta(seconds=ago_s)).strftime("%Y%m%d-%H%M%S")
    f = d / f"{room}.json"
    f.write_text(json.dumps({"room": room, "to": to, "title": title, "status": "ended",
                             "reached": True, "started_at": started,
                             "brief": f"# {title}\n\n## Goal\nGet the out-the-door price on the gray SUV.\n",
                             "transcript": [["15:23:10", "Them", f"{title.split(':')[0]}, this is Dana."],
                                            ["15:23:20", "Agent", "Could Joe call Alex back on this number?"]],
                             **kw}))
    os.utime(f, (time.time() - ago_s + 600, time.time() - ago_s + 600))


live("call-dealer", DEALER, "Lakeview Motors: SUV price", 3 * 3600)
live("call-other", "+15555550150", "Pharmacy refill", 2 * 3600)
live("call-old", "+15555550151", "Something from last week", 5 * 86400)
live("in-stranger", "+15555550123", "A call to Alex's number from +15555550123", 600, inbound=True, errand=False)

# 1. The dealer's main number rings back: the errand, and the owner can be dialed in.
m = agent.inbound_meta(Leg(DEALER))
check(m["continuing"] and "Lakeview" in m["brief"] and "THEY ARE CALLING BACK" in m["brief"],
      "the number we called rings back: the agent carries that errand on")
check(m["owner_phone"] == "+15555550199" and m["owner_name"] == "Alex", "  ... and can dial the owner in")
check("Lakeview Motors, this is Dana" in m["brief"], "  ... and knows what was said on that call")

# 2. Their texting line: matched through the texts it sent.
texts = CALLS / "texts.jsonl"
texts.write_text(json.dumps({"at": time.time() - 2 * 3600, "from": TEXTLINE, "to": OURS,
                             "text": "This is Dana from Lakeview Motors, call me back"}) + "\n")
m = agent.inbound_meta(Leg(TEXTLINE))
check(m["continuing"] and m["brief"].startswith("# Lakeview") and "call me back" in m["brief"],
      "a number that texted us rings: matched to the errand its texts name, the texts in the brief")
texts.write_text(json.dumps({"at": time.time() - 2 * 3600, "from": TEXTLINE, "to": OURS,
                             "text": "Call me back"}) + "\n")
m = agent.inbound_meta(Leg(TEXTLINE))
check(not m["continuing"] and "Lakeview" in m["brief"] and "Pharmacy" in m["brief"] and "Call me back" in m["brief"],
      "  ... texts that don't say which: the latest errands and the texts, and the agent asks")
texts.unlink()

# 3. A salesperson's own cell: offered the latest errands, the old one left out.
m = agent.inbound_meta(Leg(CELL))
check(not m["continuing"] and "Lakeview" in m["brief"] and "Pharmacy" in m["brief"],
      "an unknown number: the agent is given the latest errands to match what they say")
check("last week" not in m["brief"] and "+15555550123" not in m["brief"].split("lately", 1)[-1],
      "  ... not an old one, and not a stranger's call we only took a message on")
check(m["owner_phone"] == "+15555550199" and not m["errand"],
      "  ... may dial the owner in for one of them; its own next call is not a call-back")

# 4. Nothing of ours lately: a polite message, never the owner's phone.
for f in (CALLS / "live").glob("call-*.json"):
    os.utime(f, (time.time() - 4 * 86400, time.time() - 4 * 86400))
m = agent.inbound_meta(Leg(CELL))
check(m["owner_phone"] is None and "take a message" in m["brief"], "a stranger: take a message, never ring the owner")

# 5. Another number of this install (a test call, or a loop) never rings the owner, even about an errand.
live("call-spare", SPARE, "Test errand", 600)
m = agent.inbound_meta(Leg(SPARE))
check(m["continuing"] and m["owner_phone"] is None, "a call from our own second number never rings the owner")
check(agent.our_number(OURS) and agent.our_number("(555) 555-0100") and not agent.our_number(CELL),
      "  ... our numbers are matched whatever the format, and only those")

# 6. A service on top decides whose line was rung (the owner_for_number hook).
SAMS, PLUMBER = "+15555550177", "+15555550188"


class TwoOwners(hooks.Hooks):
    def owner_for_number(self, dialed: str) -> dict | None:
        if dialed == SAMS:
            return {"id": "u_sam", "name": "Sam", "phone": "+15555550166", "pronouns": "she", "agent_name": "Robin"}
        if dialed == "+15555550178":
            return {"id": "u_kim", "name": "Kim"}  # an owner with no phone on file
        return None


hooks.use(TwoOwners())
try:
    live("call-plumber", PLUMBER, "Keystone Lock and Key: lock quote", 900, user="u_sam")
    m = agent.inbound_meta(Leg(PLUMBER, SAMS))
    check(m["user"] == "u_sam" and m["continuing"] and m["owner_phone"] == "+15555550166"
          and m["owner_name"] == "Sam" and m["owner_pronouns"] == "she" and m["agent_name"] == "Robin",
          "the hook names the owner: their errand, their phone, their pronouns and agent name")
    m = agent.inbound_meta(Leg("+15555550189", SAMS))
    check(m["user"] == "u_sam" and "Keystone" in m["brief"] and "Lakeview" not in m["brief"] and "Sam's number" in m["brief"],
          "  ... a stranger on that line sees only that owner's errands, never the default owner's")
    live("call-kim", "+15555550190", "Cedar Street Storage: unit hours", 900, user="u_kim")
    m = agent.inbound_meta(Leg("+15555550190", "+15555550178"))
    check(m["continuing"] and not m["owner_phone"], "  ... an owner with no phone on file is never replaced by .env's")
    m = agent.inbound_meta(Leg(DEALER))
    check(m["user"] == "" and m["owner_name"] == "Alex", "  ... a number the hook doesn't know is the default owner's")
finally:
    hooks.use(hooks.Hooks())

# 7. The stranger brief from before the "errand" key still reads as a stranger's call.
check(not agent.is_errand({"title": "A call to Alex's number from 5555550123"}), "old stranger calls are not errands")
check(agent.is_errand({"title": "Lakeview Motors: SUV price"}), "  ... and an ordinary title is an errand")

# 8. Texts go after the call-back window.
texts.write_text(json.dumps({"at": time.time() - 4 * 86400, "from": TEXTLINE, "text": "x"}) + "\n")
privacy.sweep(CALLS)
check(not texts.exists(), "texts older than the call-back window are deleted")

print("INBOUND OK" if not failed else f"INBOUND BROKEN ({', '.join(failed)})")
sys.exit(1 if failed else 0)
