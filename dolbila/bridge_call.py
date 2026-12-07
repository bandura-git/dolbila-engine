"""Pure server-side bridge: ring person A, then dial number B into the same LiveKit room, optionally
sending DTMF on B's leg after it answers (LiveKit SIP 'dtmf' field: digits, 'w' = 0.5 s pause).
No agent, no audio through this Mac: use it when the Mac's uplink is too poor for the voice agent
(e.g. on a phone hotspot). Usage:
  python -m dolbila.bridge_call --a +15555550142 --b +15555550199 --dtmf "wwww...4" [--a-name Mom]
"""
import argparse, asyncio, time
from google.protobuf.duration_pb2 import Duration
from livekit import api

from . import config  # noqa: F401
from . import routes  # noqa: E402

async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, help="E.164 number rung first (the person)")
    p.add_argument("--b", required=True, help="E.164 number dialed second (the service)")
    p.add_argument("--dtmf", default="", help="digits to send on B after answer; w = 0.5 s wait")
    p.add_argument("--a-name", default="person")
    p.add_argument("--b-name", default="service")
    p.add_argument("--live-b", action="store_true",
                   help="ring A first, then dial B without waiting: A hears B's menu and ringing live")
    p.add_argument("--service-first", action="store_true",
                   help="dial B and finish its DTMF menu first, then ring A (A never waits in silence)")
    a = p.parse_args()
    room = f"bridge-{a.b.lstrip('+')}-{int(time.time())}"
    async with api.LiveKitAPI() as lk:
        async def dial(n: str, ident: str, dtmf: str = "", wait: bool = True) -> None:
            trunks = routes.lines(n)
            if not trunks:
                raise SystemExit(f"Not calling {n}: {routes.NOT_AVAILABLE}")
            await lk.sip.create_sip_participant(api.CreateSIPParticipantRequest(
                room_name=room, **routes.sip_line(trunks[0]), sip_call_to=n,
                participant_identity=ident, participant_name=ident, wait_until_answered=wait, dtmf=dtmf,
                ringing_timeout=Duration(seconds=45), max_call_duration=Duration(seconds=3600)))
        if a.service_first:
            # The person answered, waited 43 s in silence while the service's menu ran, and hung up.
            try:
                await dial(a.b, a.b_name, a.dtmf)
                print(f"{time.strftime('%H:%M:%S')} {a.b_name} ({a.b}) answered, menu keys sent; ringing {a.a}")
            except api.TwirpError as e:
                print(f"{a.b_name} did not connect: {e.message}")
                await lk.room.delete_room(api.DeleteRoomRequest(room=room)); return
            try:
                await dial(a.a, a.a_name)
                print(f"{time.strftime('%H:%M:%S')} {a.a_name} ({a.a}) answered; bridged in room {room}")
            except api.TwirpError as e:
                print(f"{a.a_name} did not answer: {e.message}")
                await lk.room.delete_room(api.DeleteRoomRequest(room=room)); return
        else:
          try:
            await dial(a.a, a.a_name)
            print(f"{time.strftime('%H:%M:%S')} {a.a_name} ({a.a}) answered; dialing {a.b}")
          except api.TwirpError as e:
            print(f"{a.a_name} did not answer: {e.message}"); return
          try:
            await dial(a.b, a.b_name, a.dtmf, wait=not a.live_b)
            print(f"{time.strftime('%H:%M:%S')} {a.b_name} ({a.b}) answered; bridged in room {room}" + (f"; DTMF queued: {a.dtmf!r}" if a.dtmf else ""))
          except api.TwirpError as e:
            print(f"{a.b_name} did not connect: {e.message}")
            await lk.room.delete_room(api.DeleteRoomRequest(room=room)); return
        # watch until the room empties
        while True:
            await asyncio.sleep(10)
            rooms = await lk.room.list_rooms(api.ListRoomsRequest(names=[room]))
            if not rooms.rooms:
                print(f"{time.strftime('%H:%M:%S')} room closed"); return
            n = rooms.rooms[0].num_participants
            print(f"{time.strftime('%H:%M:%S')} participants: {n}")
            if n < 2:
                await lk.room.delete_room(api.DeleteRoomRequest(room=room))
                print(f"{time.strftime('%H:%M:%S')} one side left; bridge closed"); return


if __name__ == "__main__":
    asyncio.run(main())
