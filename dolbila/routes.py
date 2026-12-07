"""Which line reaches a number cheapest: Zadarma for Ukraine and the other places Telnyx overcharges, Telnyx
for the rest. Shared by the agent's calls (agent.py) and the no-AI three-way call (mcp_server.py); a call to a
Ukrainian mobile through Telnyx costs 35.6¢ a minute instead of 4¢.

A number Telnyx overcharges is never dialed through Telnyx: if Zadarma can't place the call, the
call doesn't happen, so no call ever runs at a loss.
TELNYX_FALLBACK=on brings Telnyx back as the fallback."""

from __future__ import annotations

import os

# Zadarma bills by the second and charges 25-90% less than Telnyx to these (Ukraine mobiles 22¢ vs
# 35.6¢, Turkish mobiles 20¢ vs 36¢, Georgia 27¢ vs 49¢).
# Turkish landlines and 0850/444 lines stay on Telnyx at 4¢. The trunk is a LiveKit
# outbound trunk to sip.zadarma.com; without ZADARMA_TRUNK_ID every call goes through Telnyx.
ZADARMA_TRUNK_ID = os.getenv("ZADARMA_TRUNK_ID", "")
# Zadarma prices Ukraine by the caller ID: 22¢ a minute to mobiles from our US numbers, 4¢ from an
# EU number bought from Zadarma, 2¢ from a
# Ukrainian one. Shown on every Zadarma call: a user's own number isn't connected in Zadarma, so
# Zadarma would replace it with the account's default caller ID.
ZADARMA_CALLER_ID = os.getenv("ZADARMA_CALLER_ID", "")
ZADARMA_PREFIXES = (
    "380", "905", "995", "374", "375", "41", "377", "378", "382", "387",  # Europe's edges, Turkey mobiles
    "852", "886", "66", "977", "960", "966", "98", "218", "213", "249",  # Asia, Middle East, North Africa
    "222", "224", "229", "231", "233", "234", "236", "238", "241", "242", "264", "269",  # Africa
    "501", "502", "504", "505", "591", "593", "597", "598", "680",  # Latin America, Palau
    "1684", "1473", "1284", "1767", "1242", "1809", "1829", "1849")  # Caribbean and Pacific +1 lines
# SIP answers that come from the person called, not the carrier: never worth redialing elsewhere.
CALLEE_SAID_NO = {"486", "480", "487", "600", "603", "408"}
TELNYX_FALLBACK = os.getenv("TELNYX_FALLBACK", "") == "on"
# What the user hears when a costly number has no Zadarma line (no Telnyx call, which costs up to 36¢ a minute).
NOT_AVAILABLE = "Calls to this country aren't available yet."


def costly(to: str) -> bool:
    """Telnyx charges 20-49¢ a minute to reach `to`."""
    return to.lstrip("+").startswith(ZADARMA_PREFIXES)


def lines(to: str) -> list[str]:
    """The trunks to try for `to`, in order: Zadarma where it's cheaper, then Telnyx ("") only where Telnyx is
    cheap too, or with TELNYX_FALLBACK=on. Empty: no cheap way to make this call."""
    out = [ZADARMA_TRUNK_ID] if zadarma_trunk(to) else []
    if TELNYX_FALLBACK or not costly(to):
        out.append("")
    return out


NO_LINE = ("no phone line is set up yet. Run `uv run dolbila setup telnyx` (or `dolbila setup trunk` for another "
           "provider), which writes SIP_OUTBOUND_TRUNK_ID into .env, then restart the worker. "
           "See docs/real-calls.md. A rehearsal (`uv run dolbila rehearse`) needs no line.")


def has_line(to: str) -> bool:
    """A trunk can carry a call to `to`."""
    return bool(os.getenv("SIP_OUTBOUND_TRUNK_ID") or zadarma_trunk(to))


def sip_line(trunk: str) -> dict:
    """create_sip_participant arguments for a call on `trunk` ("" is Telnyx), showing the trunk's own number."""
    if not trunk:
        return {"sip_trunk_id": os.environ["SIP_OUTBOUND_TRUNK_ID"]}
    frm = zadarma_caller_id("")
    return {"sip_trunk_id": trunk, "sip_number": frm or None, "headers": zadarma_headers(frm)}


def zadarma_trunk(to: str) -> str:
    """The Zadarma trunk when it's the cheaper way to reach `to`, else ""."""
    return ZADARMA_TRUNK_ID if ZADARMA_TRUNK_ID and to.lstrip("+").startswith(ZADARMA_PREFIXES) else ""


def zadarma_caller_id(own: str) -> str:
    """The number to show on a Zadarma call."""
    return ZADARMA_CALLER_ID or own


def zadarma_headers(frm: str) -> dict[str, str] | None:
    """Zadarma ignores From on a password-auth trunk and shows the account's default caller ID unless
    P-Asserted-Identity names a number connected in the account."""
    return {"P-Asserted-Identity": f"<sip:{frm.lstrip('+')}@sip.zadarma.com>"} if frm else None
