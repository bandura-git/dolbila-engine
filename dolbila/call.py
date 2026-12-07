"""Place one call: hand the worker a number and a brief.

dolbila call --to +15555550142 --brief dolbila/briefs/dentist.md
dolbila call --test --fake fake-desk --persona hardline --brief dolbila/briefs/law-firm.md   # no phone call

The worker (dolbila worker dev) must be running. A real call is checked against the blocklist and the daily
cap first (safety.py); --test talks to a fake line inside LiveKit and never dials.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from livekit import api

from . import config, routes
from .brand import WORKER_NAME
from .hooks import get as hooks


NO_WORKER = ("No worker picked the call up within {s} seconds, so nothing was dialed. Start one in another terminal "
             "with `uv run dolbila worker dev` (from this folder, so it reads the same .env), then try again.")


TAKE_S = 20  # a running worker accepts a dispatch within a second or two


async def taken(lk: api.LiveKitAPI, room: str) -> bool:
    """A worker accepted the dispatch to `room` within TAKE_S seconds."""
    for _ in range(TAKE_S):
        for d in await lk.agent_dispatch.list_dispatch(room_name=room):
            if d.state.jobs:
                return True
        await asyncio.sleep(1)
    return False


async def dispatch(a: argparse.Namespace) -> str:
    meta = {
        "to": a.to,
        "brief": Path(a.brief).read_text(),
        "owner_phone": a.owner_phone,
        "owner_name": a.owner_name,
        "owner_pronouns": a.owner_pronouns,
        "test": a.test,
        "speak_first": a.speak_first,
        "language": a.language,
        "connect_after_keys": a.connect_after_keys,
        "voice": a.voice,
    }
    room = f"{'test' if a.test else 'call'}-{os.urandom(4).hex()}-{int(time.time())}"
    async with api.LiveKitAPI() as lk:  # reads LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET
        d = await lk.agent_dispatch.create_dispatch(
            api.CreateAgentDispatchRequest(agent_name=a.agent, room=room, metadata=json.dumps(meta)))
        if a.test:
            await lk.agent_dispatch.create_dispatch(
                api.CreateAgentDispatchRequest(agent_name=a.fake, room=room,
                                               metadata=json.dumps({"persona": a.persona})))
        if not a.test and not await taken(lk, room):
            await lk.room.delete_room(api.DeleteRoomRequest(room=room))  # the dispatch must not fire later
            return NO_WORKER.format(s=TAKE_S)
    return f"Dispatched {d.id} to room {room}. " + (f"Test with {a.fake}." if a.test else f"Calling {a.to}.")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="dolbila call", description=__doc__.split("\n\n")[0])
    p.add_argument("--to", default="", help="E.164 number to call (not needed with --test)")
    p.add_argument("--brief", required=True, help="Markdown file with the goal, the facts and any menu tips")
    p.add_argument("--owner-phone", default=os.getenv("OWNER_PHONE"), help="Your phone, for the patch-in")
    p.add_argument("--owner-name", default=os.getenv("OWNER_NAME"), help="Who the call is for")
    p.add_argument("--owner-pronouns", default=os.getenv("OWNER_PRONOUNS", "he"), choices=["she", "he"])
    p.add_argument("--test", action="store_true", help="No phone call: talk to a fake line inside LiveKit")
    p.add_argument("--fake", default="fake-desk",
                   help="With --test: fake-desk, fake-agency, fake-voicemail or fake-screener")
    p.add_argument("--persona", default="", help="With --fake fake-desk: direct, curt, hardline, listener, "
                                                 "cutter, dispatcher")
    p.add_argument("--agent", default=WORKER_NAME, help="Worker to dispatch (default: AGENT_NAME)")
    p.add_argument("--speak-first", action="store_true", help="Calling a person: open as soon as they pick up")
    p.add_argument("--language", default="en", choices=["en", "uk", "ru"], help="Language the other side speaks")
    p.add_argument("--voice", default="", choices=["", "gpt-live", "engine"],
                   help="Who talks once a person is on (default: DOLBILA_VOICE)")
    p.add_argument("--connect-after-keys", action="store_true",
                   help="Bridge the owner in right after the first menu key (e.g. the language choice)")
    a = p.parse_args(argv)
    if not a.owner_name:
        sys.exit("Who is the call for? Set OWNER_NAME in .env or pass --owner-name.")
    if a.test:
        a.to = a.to or "+15555550100"  # never dialed: the fake line joins the room instead
    elif not a.to:
        sys.exit("--to is required for a real call.")
    elif why := hooks().refuse_call(a.to, config.DATA_DIR, {}):
        sys.exit(f"Not dialed: {why}.")
    elif not routes.has_line(a.to):
        sys.exit(f"Not dialed: {routes.NO_LINE}")
    if not os.getenv("DOLBILA_KEYS_CHECKED") and (problems := config.key_problems()):
        sys.exit("\n".join(["Not started:", *problems]))
    out = asyncio.run(dispatch(a))
    if out.startswith("No worker"):
        sys.exit(out)
    print(out)
    print("Watch progress in the worker terminal; the transcript lands in calls/ when the call ends.")


if __name__ == "__main__":
    main()
