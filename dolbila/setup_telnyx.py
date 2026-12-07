"""One-time Telnyx + LiveKit setup for outbound calls.

Needs in .env: TELNYX_API_KEY, LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET.

python -m dolbila.setup_telnyx                    # lists your Telnyx numbers and their current use
python -m dolbila.setup_telnyx --number +1XXXXXXXXXX

Creates an outbound voice profile and an FQDN connection with a generated SIP login,
attaches the number to it, registers a LiveKit outbound trunk, and writes
SIP_OUTBOUND_TRUNK_ID and the SIP login into .env. It refuses to move a number that is
already attached to another connection unless you pass --force (that would break its current use).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import urllib.parse
import urllib.request
from pathlib import Path

from dotenv import dotenv_values, set_key
from livekit import api

from . import config

ENV = Path(os.getenv("DOLBILA_ENV_FILE") or ".env")
TELNYX = "https://api.telnyx.com/v2"


def tx(method: str, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(
        TELNYX + path,
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": f"Bearer {os.environ['TELNYX_API_KEY']}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Telnyx {method} {path} failed: {e.code} {e.read().decode()[:500]}")


def list_numbers() -> list[dict]:
    return tx("GET", "/phone_numbers?page[size]=100").get("data", [])


async def main() -> None:
    p = argparse.ArgumentParser(prog="dolbila setup telnyx", description=__doc__.split("\n\n")[0])
    p.add_argument("--number", help="Telnyx number to use as caller ID, E.164")
    p.add_argument("--force", action="store_true", help="Move the number even if it is attached elsewhere")
    p.add_argument("--env", default=str(ENV), help="The .env with the LiveKit keys; the trunk is written back to it")
    p.add_argument("--name", default="dolbila-engine", help="Names the Telnyx profile and connection and the LiveKit trunk")
    p.add_argument("--livekit-url", help="LiveKit's API address when it isn't the env's own (an SSH tunnel)")
    a = p.parse_args()
    env = Path(a.env).expanduser()
    if env != ENV:
        os.environ.update({k: v for k, v in dotenv_values(env).items() if k.startswith("LIVEKIT_") and v})
    if a.livekit_url:
        os.environ["LIVEKIT_URL"] = a.livekit_url

    if not os.getenv("TELNYX_API_KEY"):
        raise SystemExit("TELNYX_API_KEY is empty in .env. Make one at https://portal.telnyx.com/#/api-keys, "
                         "put it in .env, and run this again.")
    if problems := config.key_problems(claude=False):
        raise SystemExit("\n".join(problems))
    nums = list_numbers()
    if not nums:
        raise SystemExit("This Telnyx account has no phone numbers yet. Buy one in the Telnyx portal "
                         "(Numbers > Search & Buy), then run this again.")
    if not a.number:
        print("Your Telnyx numbers:")
        for n in nums:
            print(f"  {n['phone_number']}  status={n.get('status')}  connection={n.get('connection_name') or n.get('connection_id') or '-'}")
        print("\nRe-run with --number +1... (pick one that is free, or buy one in the Telnyx portal).")
        return

    num = next((n for n in nums if n["phone_number"] == a.number), None)
    if not num:
        raise SystemExit(f"{a.number} is not on this Telnyx account.")
    if num.get("connection_id") and not a.force:
        raise SystemExit(
            f"{a.number} is attached to connection {num.get('connection_name') or num['connection_id']}. "
            "Moving it would break that use. Pick another number or pass --force."
        )

    user = a.name.replace("-", "") + secrets.token_hex(4)
    password = secrets.token_urlsafe(18)

    ovp = tx("POST", "/outbound_voice_profiles", {
        "name": a.name,
        "traffic_type": "conversational",
        "service_plan": "global",
    })["data"]
    conn = tx("POST", "/fqdn_connections", {
        "connection_name": f"{a.name}-livekit",
        "active": True,
        "anchorsite_override": "Latency",
        "transport_protocol": "TCP",
        "user_name": user,
        "password": password,
        "outbound": {"outbound_voice_profile_id": ovp["id"]},
    })["data"]
    tx("PATCH", f"/phone_numbers/{num['id']}", {"connection_id": conn["id"]})
    print(f"Telnyx: voice profile {ovp['id']}, connection {conn['id']}, number {a.number} attached.")

    async with api.LiveKitAPI() as lk:
        trunk = await lk.sip.create_sip_outbound_trunk(
            api.CreateSIPOutboundTrunkRequest(
                trunk=api.SIPOutboundTrunkInfo(
                    name=f"{a.name}-telnyx",
                    address="sip.telnyx.com",
                    numbers=[a.number],
                    auth_username=user,
                    auth_password=password,
                    headers={"X-Telnyx-Username": user},
                )
            )
        )
    for k, v in {
        "SIP_OUTBOUND_TRUNK_ID": trunk.sip_trunk_id,
        "TELNYX_SIP_USER": user,
        "TELNYX_SIP_PASSWORD": password,
        "TELNYX_NUMBER": a.number,
    }.items():
        set_key(str(env), k, v)
    print(f"LiveKit outbound trunk {trunk.sip_trunk_id} created and saved to {env}.")


if __name__ == "__main__":
    asyncio.run(main())
