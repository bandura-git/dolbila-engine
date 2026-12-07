"""One-time: register your Twilio Elastic SIP trunk as a LiveKit outbound trunk.
Prints the trunk ID to put in .env as SIP_OUTBOUND_TRUNK_ID.

python -m dolbila.setup_trunk --address my-trunk.pstn.twilio.com --number +1XXXXXXXXXX \
    --user <twilio-cred-username> --password <twilio-cred-password>
"""

from __future__ import annotations

import argparse
import asyncio

from livekit import api

from . import config  # noqa: F401


async def main() -> None:
    p = argparse.ArgumentParser(prog="dolbila setup trunk", description=__doc__.split("\n\n")[0])
    p.add_argument("--address", required=True, help="Twilio termination SIP URI, e.g. xyz.pstn.twilio.com")
    p.add_argument("--number", required=True, help="Your Twilio number (caller ID), E.164")
    p.add_argument("--user", required=True)
    p.add_argument("--password", required=True)
    a = p.parse_args()
    async with api.LiveKitAPI() as lk:
        t = await lk.sip.create_sip_outbound_trunk(
            api.CreateSIPOutboundTrunkRequest(
                trunk=api.SIPOutboundTrunkInfo(
                    name="dolbila-engine",
                    address=a.address,
                    numbers=[a.number],
                    auth_username=a.user,
                    auth_password=a.password,
                )
            )
        )
    print(f"SIP_OUTBOUND_TRUNK_ID={t.sip_trunk_id}")


if __name__ == "__main__":
    asyncio.run(main())
