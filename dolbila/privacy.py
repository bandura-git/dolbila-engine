"""ID numbers out of stored calls.

To get a call through, the brief carries what the other side checks: a date of birth, a license, account
or member number, the last four of a card. The agent reads them out on the call, so the transcript has
them too. mask(text, brief) replaces those values, as given in the brief, with their last two characters
(dates with "[date of birth]") before a finished call is written to disk. Confirmation numbers the other
side gives are not in the brief and stay.
"""
from __future__ import annotations

import re
from datetime import datetime

LABEL = re.compile(
    r"\b(date of birth|birth ?date|d\.?o\.?b\.?|born on|ssn|social security( number)?|"
    r"(driver'?s )?licen[cs]e( number| no\.?| #)?|passport( number)?|account( number| no\.?| #)?|acct\.?|"
    r"member( id| number)|subscriber id|policy( number| no\.?| #)?|medicare( number| id)?|medicaid( number| id)?|"
    r"(card|routing) number|last (four|4)|pin|passcode|password|security (code|answer|word)|"
    r"tax id|ein|itin)\b", re.I)
EMPTY = re.compile(r"^\W*(missing|unknown|not (given|known|on hand)|none|n/?a|nothing)\b", re.I)
DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%m-%d-%Y", "%m.%d.%Y", "%B %d, %Y", "%B %d %Y", "%b %d, %Y",
                "%b %d %Y", "%d %B %Y", "%d %b %Y")
SEP = r"[\s.\-/]?"


def _date(value: str) -> datetime | None:
    v = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", value.strip(" .;,()"))
    for f in DATE_FORMATS:
        try:
            return datetime.strptime(v, f)
        except ValueError:
            pass
    m = re.search(r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}|[A-Z][a-z]+ \d{1,2}(st|nd|rd|th)?,? \d{4})\b", value)
    return _date(m.group(1)) if m and m.group(1) != value.strip(" .;,()") else None


def _date_pattern(d: datetime) -> str:
    month = rf"({d:%B}|{d:%b}\.?)"
    day = rf"0?{d.day}(st|nd|rd|th)?"
    num = rf"0?{d.month}[/\-.]0?{d.day}[/\-.]{d.year}|{d.year}-{d.month:02d}-{d.day:02d}"
    return rf"\b({month}\s+{day},?\s+{d.year}|{day}\s+{month},?\s+{d.year}|{num})\b"


def rules(brief: str) -> list[tuple[re.Pattern, str]]:
    """(pattern, replacement) for every ID value the brief gives."""
    out: list[tuple[re.Pattern, str]] = []
    for line in (brief or "").splitlines():
        for m in LABEL.finditer(line):
            value = re.split(r"[;|]", line[m.end():], maxsplit=1)[0]
            value = re.sub(r"^\s*('s|s)?\s*(:|=|-|is|was|are)?\s*", "", value, flags=re.I).strip()
            if not value or EMPTY.search(value):
                continue
            if d := _date(value):
                out.append((re.compile(_date_pattern(d), re.I), "[date of birth]"))
                continue
            for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]{2,}[A-Za-z0-9]", value):
                core = tok.replace("-", "")
                if sum(c.isdigit() for c in core) >= 3:
                    out.append((re.compile(r"(?<![A-Za-z0-9])" + SEP.join(map(re.escape, core))
                                           + r"(?![A-Za-z0-9])", re.I), "••••" + core[-2:]))
    return out


def mask(text: str, brief: str, _rules: list | None = None) -> str:
    for pat, rep in (rules(brief) if _rules is None else _rules):
        text = pat.sub(rep, text)
    return text



CALLBACK_S = 72 * 3600  # how long a finished call's live file is kept, so a call-back can be matched to it


def sweep(calls, now: float | None = None) -> int:
    """Past the call-back window a finished call's live file and journal are deleted: the masked write-up
    is all that stays. Texts kept for matching a call-back go after the same window. Returns files removed."""
    import json
    import time

    now = now or time.time()
    n = 0
    for f in list(calls.glob("texts.jsonl")) + list(calls.glob("*/texts.jsonl")) if calls.exists() else []:
        try:
            lines = [ln for ln in f.read_text().splitlines() if ln.strip()]
            kept = [ln for ln in lines if now - (json.loads(ln).get("at") or 0) <= CALLBACK_S]
        except (OSError, ValueError):
            continue
        if len(kept) != len(lines):
            n += len(lines) - len(kept)
            f.write_text("".join(ln + "\n" for ln in kept)) if kept else f.unlink(missing_ok=True)
    live = calls / "live"
    for f in live.glob("*.json") if live.exists() else []:
        if now - f.stat().st_mtime <= CALLBACK_S:
            continue
        try:
            if json.loads(f.read_text()).get("status") in ("starting", "in progress"):
                continue
        except (OSError, ValueError):
            pass
        f.unlink(missing_ok=True)
        f.with_suffix(".log").unlink(missing_ok=True)
        n += 1
    return n
