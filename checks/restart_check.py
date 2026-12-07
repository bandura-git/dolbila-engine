"""A restart mid-call loses nothing: the journal, the hand-over to the next worker, the write-up of a call
that died. Places no call and touches no live data (everything runs in a temp folder, LiveKit is faked).

    uv run checks/restart_check.py
      -> one line per check, then "RESTART OK" with exit 0, or "RESTART BROKEN (...)" with exit 1.

The failure this guards: a restart landed while a rep was quoting a price. The worker died, LiveKit gave the
job to the next worker, which dialed again (hanging up the line still connected to the rep), started over
from the menu, re-asked what was answered, and the first part left no transcript.
"""
import asyncio
import json
import os
import sys
import time

import _helpers  # noqa: F401

from dolbila import agent
from dolbila import mcp_server as srv

failed: list[str] = []


def check(label, cond, extra=""):
    print(("ok   " if cond else "FAIL ") + label + (f"  <{extra}>" if extra and not cond else ""))
    if not cond:
        failed.append(label)


LIVE = agent.CALLS_DIR / "live"
room = "call-15555550142-1700000001"

# 1. Every line and event is journaled the moment it happens --------------------------------------------
st = agent.CallState(to_number="+15555550142", brief="# Lakeview Motors: lease questions\n\n## Goal\nGet lease numbers.\n",
                     owner_name="Sam", owner_phone="+15555550199", room=room)
st.log("call answered")
st.live.append(("09:47:10", "Them", "Lakeview Motors, this is Marco in sales."))
st.write_live()
st.live.append(("09:47:20", "Agent", "Hi Marco, when could a seven-seat SUV be delivered?"))
st.live.append(("09:47:31", "Them", "Four to eight weeks, nothing in inventory."))
st.write_live()
st.notes.append(("09:48", "Delivery is answered; ask the residual and money factor next."))
st.log("note from Sam: Delivery is answered; ask the residual and money factor next.")
journal = (LIVE / f"{room}.log").read_text().splitlines()
check("the journal has every line, once, in order",
      [ln for ln in journal if " event: " not in ln] == [
          "09:47:10 Them: Lakeview Motors, this is Marco in sales.",
          "09:47:20 Agent: Hi Marco, when could a seven-seat SUV be delivered?",
          "09:47:31 Them: Four to eight weeks, nothing in inventory."], journal)
check("and the events (the owner's notes among them)", any("note from Sam" in ln for ln in journal))
d = json.loads((LIVE / f"{room}.json").read_text())
check("the live file keeps the whole transcript and the notes", len(d["said"]) == 3 and d["notes"])

# 2. The next worker carries on instead of starting over --------------------------------------------------
prior = agent.prior_run(room)
nxt = agent.CallState(to_number="+15555550142", brief=st.brief, owner_name="Sam", owner_phone="+15555550199")
agent.carry_over(nxt, prior)
check("it knows the call was cut off and must not start over", "CUT OFF AND YOU ARE PICKING IT BACK UP" in nxt.brief)
check("it has the transcript (Marco, the delivery answer)", "Marco in sales" in nxt.brief and "Four to eight" in nxt.brief)
check("it has the owner's notes", nxt.notes == [("09:48", "Delivery is answered; ask the residual and money factor next.")])
check("it keeps the call's start time, so it stays one call", nxt.started_at == st.started_at)
check("the instructions carry the notes", "residual and money factor" in agent.instructions(nxt))
nxt.room = room
nxt.log("picked the call back up after a restart")
nxt.live.append(("09:58:02", "Agent", "Sorry, I lost you for a second. You said four to eight weeks."))
nxt.write_live()
d = json.loads((LIVE / f"{room}.json").read_text())
check("its live file still shows the part before the restart",
      len(d["said"]) == 4 and d["said"][0][2].startswith("Lakeview"))
journal2 = (LIVE / f"{room}.log").read_text().splitlines()
check("the journal only grows: nothing before the restart is lost or repeated",
      journal2[:len(journal)] == journal and sum("Marco in sales" in ln for ln in journal2) == 1)
log = agent.write_call_log(nxt, {"items": [{"type": "message", "role": "assistant", "created_at": time.time(),
                                             "content": ["Sorry, I lost you for a second. You said four to eight weeks."]}]})
text = log.read_text()
check("the call log has both parts, with the restart marked",
      "Marco in sales" in text and "restarted mid-call" in text and "lost you for a second" in text)

# A finished call is never dialed again ------------------------------------------------------------------
d["status"] = "ended"
(LIVE / f"{room}.json").write_text(json.dumps(d))
check("a call that already ended reads as ended (the entrypoint then does nothing)",
      agent.prior_run(room)["status"] == "ended")
check("a call the restart caught long ago isn't redialed", agent.REDIAL_WITHIN_S <= 15 * 60)
check("a resumed call on a phone menu stays silent (no 'are you with me?' to a robot)",
      "if not state.human_on_line:" in open(agent.__file__).read())

# 3. A call that died with no worker to pick it up still gets its transcript -----------------------------
lost = "call-15555550100-1700000002"
st3 = agent.CallState(to_number="+15555550100", brief="# Lost call\n", owner_name="Alex", owner_phone=None, room=lost)
st3.status = "in progress"
st3.live.append(("09:45:40", "Them", "Marco speaking, so the lease would be"))
st3.log("call answered")
old = time.time() - 600
os.utime(LIVE / f"{lost}.json", (old, old))


class FakeLK:
    """LiveKit with no rooms: the call's room is gone."""

    def __init__(self, *a, **k):
        self.room = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def list_rooms(self, req):
        return type("R", (), {"rooms": []})()


real_lk, srv.api.LiveKitAPI = srv.api.LiveKitAPI, FakeLK
try:
    asyncio.run(srv.rescue_lost_calls())
    idx = (srv.CALLS / "INDEX.md").read_text()
    check("list_calls has it, marked as cut off", "Lost call" in idx and "cut off" in idx, idx[-300:])
    md = sorted(srv.CALLS.glob("*_15555550100.md"))
    check("with its transcript", bool(md) and "Marco speaking, so the lease would be" in md[0].read_text())
    d3 = json.loads((LIVE / f"{lost}.json").read_text())
    check("it no longer shows as live", d3["status"] == "failed" and "said" not in d3)
    check("its journal is gone once written up", not (LIVE / f"{lost}.log").exists())
    asyncio.run(srv.rescue_lost_calls())
    check("written up once", (srv.CALLS / "INDEX.md").read_text().count("Lost call") == 1)
finally:
    srv.api.LiveKitAPI = real_lk

# 4. A shutdown drains: the worker lets live calls finish, for as long as the longest call may run --------
check("the worker drains as long as the longest call", agent.server._drain_timeout >= agent.MAX_CALL_HOURS * 3600)

print("RESTART OK" if not failed else f"RESTART BROKEN ({', '.join(failed)})")
sys.exit(1 if failed else 0)
