"""The tools an AI chat app uses to place and follow calls: an MCP server for one owner.

dolbila mcp                      # stdio, for a desktop app or a coding agent on this machine
PORT=8080 dolbila mcp            # streamable HTTP at /<DOLBILA_MCP_TOKEN>/mcp, for a remote connector

Single-user: the owner is OWNER_NAME / OWNER_PHONE from .env, calls are plain files under calls/. Accounts,
sign-in and billing are not part of the engine; a service adds them around these tools (hooks.py).
"""

from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import re
import secrets
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from google.protobuf.duration_pb2 import Duration
from livekit import api
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from . import config, privacy, routes
from .brand import DISPLAY_NAME, WORKER_NAME
from . import call as call_mod
from .call import NO_WORKER, taken
from .hooks import get as hooks

DATA = config.DATA_DIR
CALLS = config.CALLS_DIR
LOGS = DATA / "logs"
logger = logging.getLogger("dolbila.mcp")

PRONOUNS = {"he": {"he": "he", "him": "him", "his": "his", "himself": "himself"},
            "she": {"he": "she", "him": "her", "his": "her", "himself": "herself"}}
ROW = re.compile(r"^\| (.*?) \| (.*?) \| (.*?) \| (.*?) \| (.*?) \| \[(.+?)\.md\]")

# Chat apps keep only the start of these instructions and load the tools when needed, so this text is what
# the model always has. What happens during a call (dial-ins, questions for the user, guide_call) is said
# where it's needed: in call_status's replies and the tool descriptions.
mcp = FastMCP(
    "dolbila",
    instructions=(
        "Real outbound phone calls by an AI voice agent that speaks for the user "
        f"({os.getenv('OWNER_NAME') or 'the owner'}). It navigates phone menus, waits on hold, talks to people, "
        "leaves voicemail, and can patch the user into the call. "
        "Only place a call the user asked for. The agent knows only what you pass and can't ask you anything "
        "once the call is live, so plan the call before you dial. 1) Research the place (its website, event "
        "pages, menus, policies, hours, booking rules, the exact names they use) and pass it in `evidence`, "
        "with where you saw it: the agent uses it to be persistent when staff say 'we don't do that'. "
        "2) Play the call through as the person who answers: what will they ask before they can do what the "
        "user wants? Only what this call needs. A restaurant wants a name and party size; a pharmacy, doctor, "
        "bank, insurer, DMV, utility, landlord or court also checks identity (full name on the account, date "
        "of birth, address on file, account/member/policy/license number, last four of a card) and needs the "
        "case (dates, amounts, reference numbers, what happened before). Decide too what the agent may agree "
        "to: a price ceiling, other times or options, what to refuse. 3) Find each answer yourself first: "
        "this chat, the user's files, email and other tools, past calls (list_calls / get_transcript). Ask the "
        "user only for what you can't find, all in one short message, and wait. If no one can answer (a "
        "scheduled task), mark it missing and call. 4) Pass the list with its answers in `prep`; make_call "
        "won't dial without it. Anything you know and don't pass, the agent has to stall for or dial the user "
        "in to say. After make_call, poll call_status every ~20-30s and relay progress. The agent dials the "
        "user into a call only when the other side says they need a person; when it does, call_status "
        "returns a dial-in notice (what the call is, who is on the line, what they need, what to say). "
        "Their phone is already ringing by then, so relay that notice in the chat immediately and in full."
    ),
)


def _spoken_name(name: str) -> tuple[str, str, str]:
    """(the name to say, a full name, other bracketed text) for a patch_name like "Mira (Miroslava Petrenko)".
    Brackets are never said: two or more capitalized words in them are the full name for the brief, anything
    else ("mother", "my mother") goes in the brief as it is."""
    inside = [b.strip() for b in re.findall(r"[(\[]([^()\[\]]*)[)\]]", name or "") if b.strip()]
    spoken = re.sub(r"\s+", " ", re.sub(r"[(\[][^()\[\]]*[)\]]|[()\[\]]", " ", name or "")).strip()
    if not spoken:
        return (inside[0] if inside else ""), "", ""
    full = next((b for b in inside if len(b.split()) >= 2 and all(w[:1].isupper() for w in b.split())), "")
    return spoken, full, "; ".join(b for b in inside if b != full)


# --- the worker ------------------------------------------------------------------------------------
_worker: subprocess.Popen | None = None
_keys_ok = False  # LiveKit and Anthropic answered once (config.key_problems)


def _ensure_worker() -> str:
    """DOLBILA_WORKER=auto: this server starts the worker itself and keeps it. Otherwise you run it
    (dolbila worker dev, or the docker compose service) and this only dispatches to it."""
    global _worker
    if os.getenv("DOLBILA_WORKER", "external") != "auto":
        return f"worker: {WORKER_NAME}"
    if _worker and _worker.poll() is None:
        return "worker running"
    LOGS.mkdir(parents=True, exist_ok=True)
    path = LOGS / "worker.log"
    if path.exists():
        path.rename(LOGS / f"worker-{time.strftime('%Y%m%d-%H%M%S')}.log")
    _worker = subprocess.Popen([sys.executable, "-m", "dolbila.agent", "dev", "--no-reload"], cwd=DATA,
                               stdout=path.open("a"), stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(60):  # wait for it to register with LiveKit
        time.sleep(1)
        if "registered worker" in path.read_text(errors="replace")[-20000:]:
            return "worker started"
    return "worker starting (not confirmed yet)"


# What each tool does to the world, which a chat app's permission prompts go by. Reading calls never asks
# first. Placing, joining or ending a call rings or drops a real phone, so it always does. A note to a live
# call changes what the agent says but nothing that can't be taken back.
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
REAL_CALL = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=True)
LIVE_NOTE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=True)

# What make_call says instead of dialing when `prep` comes empty: a call placed without it stalls on the
# first thing the other side asks.
PREP_FIRST = (
    "Not dialed yet: `prep` is empty. Play the call through as the person who answers and list only what "
    "this call needs: what they'll ask to verify the user (e.g. date of birth, account, member or license "
    "number, address on file), the case's specifics (dates, amounts, reference numbers), and what the agent "
    "may agree to (price ceiling, other options). Find each answer in this chat, the user's files and "
    "tools, or list_calls; ask the user in one short message only for what's left. Then call make_call "
    "again with one \"<item>: <answer>\" line per item, \"<item>: missing (<why>)\" for what can't be had "
    "in time, or \"nothing needed: <why>\" for a call that needs nothing."
)

PATCH = {
    "as_soon_as_human": "## CONNECT {owner} AS SOON AS A PERSON ANSWERS\nSay one short line and connect {him}. "
                        "Don't explain the case first; {he} will speak for {himself}. If {he} can't be reached, "
                        "handle it yourself with the facts below.",
    "when_needed": "## Patch-in\nDo NOT connect {owner} unless the live person says they need {him}: a "
                   "human (\"we don't deal with AI\" or \"have {him} call us\" count: offer {him} on the line "
                   "right now), the account holder, an identity check, {his} consent. Everything else you "
                   "finish yourself, or you take the callback number. When you do connect {him}, the four "
                   "fields of connect_owner are all {he} gets while {his} phone rings: write them for {him}.",
    "never": "## Patch-in\nDo not connect {owner}. If they insist on {him}, ask how {he} should follow up.",
}


def _e164(n: str) -> str:
    d = re.sub(r"[^\d+]", "", n)
    if not d.startswith("+"):
        d = "+1" + d if len(d) == 10 else "+" + d
    return d


@mcp.tool(title="Make a phone call", annotations=REAL_CALL)
async def make_call(
    phone_number: str,
    goal: str,
    prep: str = "",
    details: str = "",
    patch_me_in: str = "when_needed",
    title: str = "",
    menu_tips: str = "",
    evidence: str = "",
    speak_first: bool = False,
    language: str = "en",
    connect_after_keys: bool = False,
    patch_number: str = "",
    patch_name: str = "",
    patch_pronouns: str = "",
) -> str:
    """Place a real phone call for the user. The agent speaks as the user's assistant, says it is an AI whenever
    asked, and never claims to be human or to be the user.

    phone_number: who to call (any US format or E.164).
    goal: what the call must achieve and what counts as done (e.g. "book a table for 2 at 8pm Friday").
          Write goal and details as plain facts and limits, never as lines to say: the agent words everything
          itself, and copied phrasing ("total all-in price with trip charge and tax") is what gets it hung up on.
    prep: your plan, made before dialing: one "<what they'll ask or the call needs>: <answer>" line per item,
          only what this call needs, e.g. "DOB: 1990-03-14", "Driver's license: D1234567 (IL)",
          "Max price: $150 all-in", "Other days OK: Tue or Thu after 3pm". Find answers yourself first (this
          chat, the user's files and tools, list_calls), ask the user only for the rest, and write
          "<item>: missing (<why>)" for what can't be had in time. A call that needs nothing (telling a
          friend you're late): "nothing needed: <why>". Empty = no call is placed.
    details: every fact the agent may need (names, account/receipt numbers, dates, addresses, preferences).
             The agent will never invent facts beyond these, and it cannot ask you mid-call: the only things
             that reach a live call are what is here and what guide_call adds later, and that takes as long
             as your next poll. So when the place may check identity (doctor, pharmacy, insurer, bank,
             airline, utility), put it in now: the full name, date of birth, the address on file, the
             member/policy/account number, the last four of a card. Whatever you know and leave out, the
             agent has to stall for or dial the user in to answer.
             When the other side must trust the user is real and entitled (a locksmith opening a lock, releasing
             a car, unit or package, account changes), include who will be there in person and how the user can
             prove it's theirs, and keep patch_me_in "when_needed": these trades often refuse an assistant and
             will only go ahead once the user is on the line.
             Insurers quoting a policy, and banks, often deal only with the named insured or account holder
             themself, and many won't quote an assistant. When that person isn't the user, pass them as
             patch_number / patch_name; when they can't be patched in, say in the brief when and how they can
             call back, so the agent books that call back instead of leaving with a main number.
    patch_me_in: "as_soon_as_human" (connect the user the moment a person answers),
                 "when_needed" (the default and the usual answer: the agent dials the user in only when the
                 live person says they need the user themself, and never to a robot or to dodge a question),
                 or "never" (only when the user truly can't take a call: asleep, in court, on a flight. A
                 "never" call can't recover when the other side says "we don't deal with AI"). Whenever the
                 agent does dial the user in, call_status returns a dial-in notice: relay it in the chat at
                 once, in full, because their phone is already ringing. The user can hang up as soon as they
                 are done, put on hold or transferred on: the agent stays on the line, picks the conversation
                 back up, carries on, and dials them in again only if needed.
    title: short label for the call log, e.g. "Dentist appointment".
    menu_tips: optional phone-tree hints (which key to press, what to say to the robot).
    evidence: what you researched before the call and where it came from (e.g. "Website events page lists
              'Dinner Series: Truffle Season', Fri Dec 4"). The agent cites it when staff push back.
    speak_first: True when calling a person's own phone (friend, family, a direct line): the agent opens as
                 soon as they pick up instead of waiting. Leave False for businesses with phone menus.
    language: what the other side speaks: "en" (default), "uk" (Ukrainian) or "ru" (Russian; also hears
              English menu prompts). The agent hears AND speaks only this language for the whole call, so pick
              the language of the phone menu and staff. Write goal/details in English either way.
    connect_after_keys: True = bridge the patch-in person right after the first menu key (e.g. the
              language choice), so they wait in the queue themselves and talk to the operator directly.
    patch_number / patch_name: patch in someone other than the user (e.g. a family member who is the
              patient). Default: the user's own phone.
    patch_pronouns: "she" or "he" for patch_name, so the agent says "she's ordering" and not "he's".
    Returns the call id (room) to use with call_status / hang_up.
    """
    if language not in ("en", "uk", "ru"):
        return f"Unsupported language {language!r}: use 'en', 'uk' or 'ru'."
    if patch_me_in not in PATCH:
        return f"Unsupported patch_me_in {patch_me_in!r}: use one of {', '.join(PATCH)}."
    if not prep.strip():
        return PREP_FIRST
    patch_name, patch_full, patch_about = _spoken_name(patch_name)
    owner_name = patch_name or os.getenv("OWNER_NAME") or "the owner"
    owner_phone = _e164(patch_number) if patch_number else os.getenv("OWNER_PHONE")
    pronouns = patch_pronouns if patch_name else os.getenv("OWNER_PRONOUNS", "he")
    pronouns = pronouns if pronouns in PRONOUNS else "he"
    to = _e164(phone_number)
    if why := hooks().refuse_call(to, DATA, {}):
        return f"Not dialed: {why}. Tell the user that."
    if not routes.has_line(to):
        return f"Not dialed: {routes.NO_LINE} Tell the user that."
    global _keys_ok
    if not _keys_ok and not os.getenv("DOLBILA_KEYS_CHECKED"):
        if problems := await asyncio.to_thread(config.key_problems):
            return "Not dialed: " + " ".join(problems) + " Tell the user that."
        _keys_ok = True  # once per server: a key that worked a minute ago still works
    if not os.getenv("OWNER_PHONE") and not patch_number and patch_me_in != "never":
        return ("Not dialed: OWNER_PHONE is not set in .env, so the agent could not bring the user onto the call. "
                "Tell the user to add their mobile number there (or call again with patch_me_in='never').")
    title = title or goal[:60]
    patch = PATCH[patch_me_in].format(owner=owner_name, **PRONOUNS[pronouns])
    if connect_after_keys:
        patch += (f"\n{owner_name} is connected automatically right after the first menu key; "
                  "after that stay silent and let them talk.")
    brief = f"# {title}\n\n## Goal\n{goal}\n\n{patch}\n\n## Facts\n{details or '(none given)'}\n"
    if patch_full:
        brief += f"{owner_name}'s full name: {patch_full}\n"
    if patch_about:
        brief += f"About {owner_name}: {patch_about}\n"
    brief += f"\n## What they may ask for, and the answers\n{prep.strip()}\n"
    if evidence:
        brief += f"\n## What we know (use it if they push back)\n{evidence}\n"
    if menu_tips:
        brief += f"\n## Phone menu tips\n{menu_tips}\n"
    worker = _ensure_worker()
    room = f"call-{secrets.token_hex(4)}-{int(time.time())}"  # a room name says nothing about who is called
    meta = {"to": to, "brief": brief, "owner_phone": None if patch_me_in == "never" else owner_phone,
            "owner_name": owner_name, "speak_first": speak_first, "language": language,
            "connect_after_keys": connect_after_keys, "owner_pronouns": pronouns}
    async with api.LiveKitAPI() as lk:
        await lk.agent_dispatch.create_dispatch(
            api.CreateAgentDispatchRequest(agent_name=WORKER_NAME, room=room, metadata=json.dumps(meta)))
        if not await taken(lk, room):
            await lk.room.delete_room(api.DeleteRoomRequest(room=room))  # the dispatch must not fire later
            return (f"Not dialed: {NO_WORKER.format(s=call_mod.TAKE_S)} Or set DOLBILA_WORKER=auto for this server so it "
                    "starts the worker itself. Tell the user that.")
    gaps = [ln.strip() for ln in prep.splitlines() if re.search(r":\s*missing\b", ln, re.I)]
    gaps = (" Going ahead without: " + "; ".join(gaps) + ". Tell the user the agent may dial them in for "
            "these.") if gaps else ""
    return f"Calling {to}. Call id: {room}. ({worker}). Check progress with call_status('{room}').{gaps}"


# The model sees `prep` as required, so it fills it on the first try. The function still takes a call
# without it and answers PREP_FIRST, which says what to prepare, instead of a bare "Field required".
mcp._tool_manager.get_tool("make_call").parameters["required"].append("prep")


async def rescue_lost_calls() -> None:
    """Write up every call that died with its worker and left no transcript. The worker journals every
    line as it happens; a call whose live file still says it is running while LiveKit has no room for it is
    gone, and its journal becomes its log."""
    privacy.sweep(CALLS)  # call-back window over: live files go
    live = CALLS / "live"
    stuck = []
    for f in live.glob("call-*.json") if live.exists() else []:
        if time.time() - f.stat().st_mtime < 60:
            continue  # written a moment ago: running, or a new worker is picking it up
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if d.get("status") in ("starting", "in progress"):
            stuck.append((f, d))
    if not stuck:
        return
    try:
        async with api.LiveKitAPI() as lk:
            rooms = {r.name for r in (await lk.room.list_rooms(api.ListRoomsRequest())).rooms}
    except Exception:
        return  # can't tell: try again next time
    for f, d in stuck:
        if f.stem in rooms:
            continue
        journal = f.with_suffix(".log")
        lines = journal.read_text(errors="replace").splitlines() if journal.exists() else [
            f"{t} {who}: {text}" for t, who, text in d.get("said") or d.get("transcript") or []]
        try:
            started = datetime.strptime(d.get("started_at", ""), "%Y%m%d-%H%M%S")
        except ValueError:
            started = datetime.fromtimestamp(f.stat().st_ctime)
        last = datetime.fromtimestamp(f.stat().st_mtime)
        mins = max(1, round((last - started).total_seconds() / 60))
        outcome = "cut off: the worker restarted mid-call"
        said = [ln for ln in lines if " event: " not in ln]
        events = [ln.replace(" event: ", " ", 1) for ln in lines if " event: " in ln]
        md = [f"# {d.get('title') or 'call'}", "",
              f"- **When:** {started:%A, %B %-d, %Y, %-I:%M %p} ({mins} min)",
              f"- **Number:** {d.get('to', '')}", f"- **Outcome:** {outcome}", "", "## Transcript", ""]
        md += [f"*{ln[:8]}* **{ln[9:].split(':', 1)[0]}:**{ln[9:].split(':', 1)[1] if ':' in ln[9:] else ''}"
               for ln in said]
        md += ["", "## Events", ""] + [f"- {e}" for e in events]
        name = f"{started:%Y-%m-%d_%H%M%S}_{d.get('to', '').lstrip('+')}"
        row = {"when": f"{started:%Y-%m-%d %H:%M}", "number": d.get("to", ""), "purpose": d.get("title", ""),
               "min": mins, "outcome": outcome}
        brief = d.get("brief") or ""
        h = hooks()
        h.store_call(_home(d.get("user") or ""), SimpleNamespace(log_name=name, user_id=d.get("user") or ""),
                     h.mask("\n".join(md) + "\n", brief), row, None, h.mask(brief, brief), "")
        journal.unlink(missing_ok=True)
        d.update(status="failed")
        d.pop("said", None), d.pop("notes", None)
        d.setdefault("events", []).append(f"{last:%H:%M:%S} {outcome}; transcript: {name}")
        f.write_text(json.dumps(d, indent=1))


def _home(user: str = "") -> Path:
    """Where finished calls are written up. `user` is only set when a service on top runs several owners."""
    return CALLS / user if user else CALLS


def _live_calls() -> list[tuple[Path, dict]]:
    """The live-call files, oldest first."""
    live = CALLS / "live"
    out = []
    for f in sorted(live.glob("*.json"), key=lambda p: p.stat().st_mtime) if live.exists() else []:
        try:
            out.append((f, json.loads(f.read_text())))
        except (OSError, ValueError):
            continue
    return out


@mcp.tool(title="Call status", annotations=READ_ONLY)
async def call_status(call_id: str = "") -> str:
    """Live status and running transcript of a call (latest call if call_id is empty)."""
    await rescue_lost_calls()
    calls = [(f, d) for f, d in _live_calls() if not call_id or f.stem == call_id]
    if not calls:
        return "No status yet (the agent may still be dialing). Try again in a few seconds."
    f, d = calls[-1]
    out = [f"{d['title']} -> {d['to']} | status: {d['status']} | call_id: {f.stem}"
           + (f" | user patched in at {d['patched_in']}" if d.get("patched_in") else "")]
    if pi := d.get("patch_in"):
        if pi.get("left"):
            out = [f"*** THE USER HUNG UP AT {pi['left']}; THE AGENT HAS THE CALL BACK ***",
                   "Tell them in the chat: they are off the line, the agent is still on it and is carrying on "
                   f"from where they left off with {pi['who']}. Nothing was lost: everything the two of them "
                   "said is in the transcript below. If the other side needs them again, the agent will dial "
                   "them in again.",
                   ""] + out
        else:
            joined = f"joined the call at {pi['joined']}" if pi.get("joined") else "their phone is ringing now"
            out = [f"*** THE AGENT IS DIALING THE USER INTO THIS CALL ({joined}) ***",
                   "Relay this to them in the chat right now, as its own message, before anything else:",
                   f"- The call: {pi['about']}",
                   f"- On the line: {pi['who']}",
                   f"- What they need: {pi['they_ask']}",
                   f"- What to say: {pi['script'] or '(no script; tell them to just say hello and listen)'}",
                   "- Done, or put on hold? They can hang up: the agent stays on the line, gets everything that "
                   "was said, carries on, and rings them again only if needed.",
                   ""] + out
    if (q := d.get("question")) and not q.get("answered") and d.get("status") in ("starting", "in progress"):
        out = [f"*** THE AGENT NEEDS AN ANSWER FROM THE USER (asked at {q['at']}; their phone is NOT ringing) ***",
               "Ask them in the chat right now, as its own message, before anything else:",
               f"- {q['ask']}",
               "The person on the call is waiting for it. When they answer, pass it word for word with guide_call.",
               ""] + out
    out += ["", "Transcript:"] + [f"{t} {who}: {text}" for t, who, text in d["transcript"]]
    out += ["", "Events:"] + d["events"][-12:]
    return "\n".join(out)


@mcp.tool(title="Guide a live call", annotations=LIVE_NOTE)
async def guide_call(note: str, call_id: str = "") -> str:
    """Pass the agent new info or a change of plan while a call is live (the user's "say this now").

    It is not read out word for word or blurted over the other side: the agent works it in naturally,
    in its next turn if it fits or in the next quiet pause with the person, and from then on follows it
    where it changes the goal. Write it the way the user said it, e.g. "Also ask if we can come any
    weekday", "If they offer a refund to the card, take it", "Don't mention the September booking".
    call_id: the call to guide (the latest live call if empty).
    """
    running = [f for f, d in _live_calls() if (not call_id or f.stem == call_id)
               and d.get("status") in ("starting", "in progress")]
    if not running:
        return f"No live call{' ' + call_id if call_id else ''} to guide."
    f = running[-1]
    note = " ".join(note.split())
    async with api.LiveKitAPI() as lk:
        await lk.room.send_data(api.SendDataRequest(
            room=f.stem, data=note.encode(), kind=api.DataPacket.Kind.RELIABLE, topic="owner-note"))
    for _ in range(10):  # the agent logs the note when it takes it
        await asyncio.sleep(0.5)
        if any(note[:40] in e for e in json.loads(f.read_text()).get("events", [])):
            return f"The agent has the note and will work it in when it fits ({f.stem})."
    return f"Note sent to {f.stem}, but the agent hasn't confirmed it yet. Check call_status."


@mcp.tool(title="Hang up a call", annotations=REAL_CALL)
async def hang_up(call_id: str = "") -> str:
    """End a call immediately (hangs up every leg). call_id: the latest live call if empty."""
    if not call_id:  # "stop" must never wait on finding an id
        running = [f for f, d in _live_calls() if d.get("status") in ("starting", "in progress")]
        if not running:
            return "No live call to hang up."
        call_id = running[-1].stem
    async with api.LiveKitAPI() as lk:
        await lk.room.delete_room(api.DeleteRoomRequest(room=call_id))
    return f"Hung up {call_id}."


@mcp.tool(title="Three-way call, no AI", annotations=REAL_CALL)
async def three_way_call(phone_number: str, my_number: str = "") -> str:
    """No AI on the line: ring the user's own phone first, then dial phone_number into the same call.

    my_number: the phone to ring first, when the user is on another phone than their usual one
               (an office line, a borrowed phone). Default: OWNER_PHONE.
    """
    me = _e164(my_number) if my_number else os.getenv("OWNER_PHONE", "")
    if not me:
        return "There is no phone to ring first (OWNER_PHONE is not set), so there is nobody to bridge."
    to = _e164(phone_number)
    if why := hooks().refuse_call(to, DATA, {"bridge": True}):
        return f"Not dialed: {why}. Tell the user that."
    hooks().call_dialed(to, DATA, {"bridge": True})
    room = f"bridge-{int(time.time())}"

    async def dial(n: str, ident: str) -> None:
        """Every cheap line for n in turn; never the default trunk where it is expensive (routes.lines)."""
        trunks = routes.lines(n)
        if not trunks:
            raise api.TwirpError("unavailable", routes.NOT_AVAILABLE, status=503)
        for i, trunk in enumerate(trunks):
            try:
                await lk.sip.create_sip_participant(api.CreateSIPParticipantRequest(
                    room_name=room, sip_call_to=n, participant_identity=ident, wait_until_answered=True,
                    ringing_timeout=Duration(seconds=45), max_call_duration=Duration(seconds=7200),
                    **routes.sip_line(trunk)))
                return
            except api.TwirpError as e:
                if e.metadata.get("sip_status_code") in routes.CALLEE_SAID_NO:
                    raise
                if i == len(trunks) - 1:
                    if trunk:  # the cheap line was the only one allowed for this number
                        logger.warning("the alternate line refused ..%s: %s", n[-2:], e.message)
                        raise api.TwirpError("unavailable", routes.NOT_AVAILABLE, status=503) from e
                    raise

    async with api.LiveKitAPI() as lk:
        try:
            await dial(me, "owner")
        except api.TwirpError as e:
            return e.message if e.message == routes.NOT_AVAILABLE else f"Your phone didn't answer: {e.message}"
        try:
            await dial(to, "guest")
        except api.TwirpError as e:
            if e.message == routes.NOT_AVAILABLE:
                return f"You're on the line, but {to} wasn't called: {e.message}"
            return f"You're on the line, but {to} didn't connect: {e.message}"
    return f"Connected you with {to}. Call id: {room}."


def _calls() -> list[dict]:
    """Finished calls, oldest first: the transcript files and their rows in INDEX.md."""
    home = _home()
    rows: dict[str, dict] = {}
    index = home / "INDEX.md"
    if index.exists():
        for line in index.read_text(errors="replace").splitlines():
            if m := ROW.match(line):
                rows[m[6]] = {"when": m[1], "number": m[2], "purpose": m[3], "min": m[4], "outcome": m[5]}
    out = []
    for f in sorted(home.glob("*.md")) if home.exists() else []:
        if f.name == "INDEX.md" or f.name.endswith(".review.md"):
            continue
        out.append({"name": f.stem, "md": f.read_text(errors="replace"),
                    "row": rows.get(f.stem) or {"when": f.stem[:10], "number": "", "purpose": "call", "min": "",
                                                "outcome": ""}})
    return out


def _row(c: dict) -> str:
    r = c["row"]
    return f"{r['when']} | {r['number']} | {r['purpose']} | {r['min']} | {r['outcome']} | {c['name']}"


@mcp.tool(title="List past calls", annotations=READ_ONLY)
async def list_calls(limit: int = 15, search: str = "") -> str:
    """Past calls: when, number, purpose, minutes, outcome, transcript name. Without search, the latest
    `limit` calls. With search (a name, place or number), every past call whose log line or transcript
    mentions it, so use it to find someone's number before asking the user."""
    await rescue_lost_calls()
    calls = _calls()
    if not calls:
        return "No calls logged yet."
    if search := search.strip():
        word, digits = search.lower(), "".join(c for c in search if c.isdigit())

        def hit(c: dict) -> bool:
            row = _row(c).lower()
            return (word in row or (len(digits) >= 7 and digits in "".join(ch for ch in row if ch.isdigit()))
                    or word in c["md"].lower())
        calls = [c for c in calls if hit(c)]
        if not calls:
            return f"No past call mentions {search!r}."
    return "When | Number | Purpose | Min | Outcome | Transcript\n" + "\n".join(_row(c) for c in calls[-limit:])


def _pick(calls: list[dict], name: str) -> dict | None:
    if name == "latest":
        return calls[-1] if calls else None
    key = name.replace("+", "").replace("-", "").replace(" ", "").removesuffix(".md")
    matches = [c for c in calls if name.removesuffix(".md") in c["name"] or key in c["name"].replace("-", "")]
    return matches[-1] if matches else None


@mcp.tool(title="Get a call transcript", annotations=READ_ONLY)
async def get_transcript(name: str = "latest") -> str:
    """Full transcript of a past call. name: transcript name from list_calls, a phone number, or "latest"."""
    await rescue_lost_calls()
    calls = _calls()
    if not calls:
        return "No transcripts yet."
    c = _pick(calls, name)
    return c["md"] if c else f"No transcript matching {name!r}."


def _stop_worker() -> None:
    """The worker this server started goes when the server goes (the chat app closed). SIGTERM lets it finish a
    live call first: LiveKit's worker drains its jobs before it exits."""
    if _worker and _worker.poll() is None:
        try:
            os.killpg(_worker.pid, signal.SIGTERM)
        except OSError:  # already gone
            pass


def main(argv: list[str] | None = None) -> None:
    atexit.register(_stop_worker)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # a chat app that kills the server still runs atexit
    if os.getenv("PORT"):
        # A remote connector. The secret path is the only lock, so keep it long, and put TLS in front of it.
        token = os.getenv("DOLBILA_MCP_TOKEN", "")
        if len(token) < 32:
            sys.exit(f"{DISPLAY_NAME}: set DOLBILA_MCP_TOKEN to a random string of 32+ characters "
                     "(python -c 'import secrets; print(secrets.token_urlsafe(32))').")
        mcp.settings.host = os.getenv("DOLBILA_MCP_HOST", "127.0.0.1")  # 0.0.0.0 inside a container
        mcp.settings.port = int(os.environ["PORT"])
        mcp.settings.streamable_http_path = f"/{token}/mcp"
        mcp.settings.stateless_http = True  # survives restarts without clients re-initializing
        mcp.settings.log_level = "WARNING"  # access lines would print the secret path
        mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
