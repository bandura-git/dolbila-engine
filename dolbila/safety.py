"""Safe defaults, each with one clear setting.

- AI disclosure: the agent never claims to be human. Asked whether it is an AI, it always says yes. It does not
  open with it: DOLBILA_DISCLOSE_AI=on makes every call open with "I'm an AI assistant calling for <name>"
  (some places require that; see ACCEPTABLE_USE.md). DOLBILA_DISCLOSURE sets the wording; {owner} is the person
  the call is for.
- Recording: off. DOLBILA_RECORD=on keeps audio, and then DOLBILA_RECORDING_CONSENT decides what is said:
  "announce" (default) tells the other side the call may be recorded; "obtained" means you got everyone's
  consent some other way (your own test lines, a written agreement) and nothing is announced.
- Call cap: DOLBILA_MAX_CALLS_PER_DAY (default 20, 0 for none) per data folder.
- Blocklist: emergency and crisis lines are never dialed. Premium-rate and satellite prefixes are blocked
  unless DOLBILA_ALLOW_PREMIUM=on. DOLBILA_BLOCKLIST adds your own numbers or prefixes, comma separated.

None of this makes a call lawful where you are. See ACCEPTABLE_USE.md.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path


def _on(name: str, default: bool) -> bool:
    v = os.getenv(name, "").strip().lower()
    return default if not v else v not in ("0", "off", "false", "no")


# --- AI disclosure -------------------------------------------------------------------------------
DEFAULT_DISCLOSURE = "I'm an AI assistant calling for {owner}"


def disclose_ai(meta: dict | None = None) -> bool:
    """Whether this call opens by saying it's an AI. Off unless DOLBILA_DISCLOSE_AI=on; the dispatch may turn it
    on for one call, never off. Asked, the agent says it's an AI either way."""
    return _on("DOLBILA_DISCLOSE_AI", False) or bool((meta or {}).get("disclose_ai"))


def disclosure(owner: str, again: bool = False) -> str:
    """The opening words. `again`: a second call to the same number the same day."""
    line = (os.getenv("DOLBILA_DISCLOSURE") or DEFAULT_DISCLOSURE).format(owner=owner).strip().rstrip(".")
    return line.replace(" calling for ", " calling back for ", 1) if again else line


# --- recording -----------------------------------------------------------------------------------
def record() -> bool:
    return _on("DOLBILA_RECORD", False)


def recording_settings(recording: bool | None = None) -> dict:
    """What the agent must say on a recorded call. {"recording": True}: it tells them the call may be recorded,
    and gives them a human to reach if they object."""
    if not (record() if recording is None else recording):
        return {}
    consent = os.getenv("DOLBILA_RECORDING_CONSENT", "announce").strip().lower()
    return {} if consent == "obtained" else {"recording": True}


# --- blocklist -----------------------------------------------------------------------------------
# Short codes: emergency, crisis and service numbers in the countries the engine is used most.
EMERGENCY = {"911", "112", "999", "000", "110", "111", "113", "115", "117", "118", "119", "100", "101", "102",
             "103", "104", "108", "122", "123", "144", "155", "190", "192", "193", "194", "197", "988", "211",
             "311", "411", "511", "611", "711", "811", "116123", "116111"}
# Premium-rate and satellite prefixes (digits after the +): calls that bill the caller by the minute at a high rate.
PREMIUM = ("1900", "1976", "449", "4470", "4487", "49900", "49137", "3389", "39899", "34803", "34806", "34807",
           "34905", "31900", "32900", "41900", "41901", "41906", "43900", "43930", "45901", "46900", "46939",
           "47820", "47829", "48700", "61190", "6419", "979", "870", "881", "882", "883", "8816", "8817")


def _extra() -> list[str]:
    return [re.sub(r"\D", "", x) for x in os.getenv("DOLBILA_BLOCKLIST", "").split(",") if re.sub(r"\D", "", x)]


def blocked(number: str) -> str:
    """Why this number is never dialed, or ""."""
    raw = (number or "").strip()
    d = re.sub(r"\D", "", raw)
    if not d:
        return "there is no number to call"
    # +1 911, +44 999, +33 112: an emergency code written after a country code of one to three digits.
    behind_code = len(d) <= 9 and any(d[i:] in EMERGENCY for i in (1, 2, 3))
    if d in EMERGENCY or behind_code or len(d) <= 4:
        return "it is an emergency or short service number, which this agent never calls"
    if any(d.startswith(p) for p in _extra()):
        return "it is on this install's blocklist (DOLBILA_BLOCKLIST)"
    if not _on("DOLBILA_ALLOW_PREMIUM", False) and d.startswith(PREMIUM):
        return "it is a premium-rate or satellite number (DOLBILA_ALLOW_PREMIUM=on allows them)"
    return ""


# --- calls per day -------------------------------------------------------------------------------
DEFAULT_MAX_PER_DAY = 20


def max_per_day() -> int:
    try:
        return max(0, int(os.getenv("DOLBILA_MAX_CALLS_PER_DAY", DEFAULT_MAX_PER_DAY)))
    except ValueError:
        return DEFAULT_MAX_PER_DAY


def _counter(data_dir: Path) -> Path:
    return data_dir / "calls" / "calls-per-day.json"


def calls_today(data_dir: Path) -> int:
    try:
        return int(json.loads(_counter(data_dir).read_text()).get(f"{datetime.now():%Y-%m-%d}", 0))
    except (OSError, ValueError):
        return 0


def over_cap(data_dir: Path) -> str:
    """Why no more calls go out today, or ""."""
    cap = max_per_day()
    if cap and calls_today(data_dir) >= cap:
        return (f"today's limit of {cap} calls is reached (DOLBILA_MAX_CALLS_PER_DAY); it resets at midnight")
    return ""


def count_call(data_dir: Path) -> int:
    """One more call dialed today. Only today's count is kept."""
    today, n = f"{datetime.now():%Y-%m-%d}", calls_today(data_dir) + 1
    f = _counter(data_dir)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({today: n}))
    return n


def refuse(number: str, data_dir: Path) -> str:
    """Why this call must not be placed, or "". Checked where a call is requested and again right before dialing."""
    return blocked(number) or over_cap(data_dir)
