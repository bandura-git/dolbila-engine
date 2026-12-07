"""Plain 3-way call, no AI on the line: rings you first, then dials the other person into the same call.

python -m dolbila.bridge --to +1XXXXXXXXXX            (you = OWNER_PHONE from .env)
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time

from google.protobuf.duration_pb2 import Duration
from livekit import api

from . import config  # noqa: F401
from . import routes  # noqa: E402


async def dial(lk: api.LiveKitAPI, room: str, number: str, identity: str) -> None:
    trunks = routes.lines(number)
    if not trunks:
        raise SystemExit(f"Not calling {number}: {routes.NOT_AVAILABLE}")
    await lk.sip.create_sip_participant(
        api.CreateSIPParticipantRequest(
            room_name=room,
            **routes.sip_line(trunks[0]),
            sip_call_to=number,
            participant_identity=identity,
            wait_until_answered=True,
            ringing_timeout=Duration(seconds=45),
            max_call_duration=Duration(seconds=2 * 3600),
        )
    )


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--to", required=True)
    p.add_argument("--me", default=os.getenv("OWNER_PHONE"))
    a = p.parse_args()
    room = f"bridge-{int(time.time())}"
    async with api.LiveKitAPI() as lk:
        print(f"Ringing you at {a.me} ...")
        await dial(lk, room, a.me, "owner")
        print(f"You answered. Dialing {a.to} into the call ...")
        try:
            await dial(lk, room, a.to, "guest")
            print("Connected. You're both on the line.")
        except api.TwirpError as e:
            print(f"{a.to} did not connect: {e.message}. You're still on the line; hang up when done.")


if __name__ == "__main__":
    asyncio.run(main())
