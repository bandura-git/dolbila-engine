"""Shared by the checks: a data folder outside the repo, and a chat context rendered as text."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # so `uv run checks/x_check.py` finds the package without an install

# Nothing a check writes lands in the repo, and no check can reach a real trunk.
os.environ.setdefault("DOLBILA_DATA_DIR", tempfile.mkdtemp(prefix="dolbila-check-"))
os.environ["SIP_OUTBOUND_TRUNK_ID"] = "ST_fake"
os.environ["DOLBILA_KEEP_ENV"] = "DOLBILA_DATA_DIR,SIP_OUTBOUND_TRUNK_ID"  # a .env beside the repo can't undo the two above

from dolbila import config  # noqa: E402,F401  (reads .env, so a key kept there counts)

OFFLINE = "--offline" in sys.argv or not os.getenv("ANTHROPIC_API_KEY")


def online(what: str) -> bool:
    """False, with a line saying so, when a check that asks the real model must be skipped."""
    if OFFLINE:
        print(f"  skipped (needs ANTHROPIC_API_KEY): {what}")
    return not OFFLINE


def transcript(chat_ctx) -> tuple[str, str]:
    """A chat context as (instructions, the call so far): the text a model is asked to continue."""
    from dolbila import markup

    system, lines, now = [], [], ""
    items = list(chat_ctx.items)
    for i, item in enumerate(items):
        if item.type == "message":
            text = (item.text_content or "").strip()
            if item.role == "assistant":
                text = markup.strip(text).strip()
            if not text:
                continue
            if item.role in ("system", "developer"):
                if not lines:
                    system.append(text)
                elif i == len(items) - 1:
                    now = text
                else:
                    lines.append(f"[Instruction: {text}]")
            elif item.role == "user":
                lines.append(f"Them: {text}")
            else:
                lines.append(f"You: {text}" + (" [they cut you off here]" if item.interrupted else ""))
        elif item.type == "function_call":
            lines.append(f"[You used {item.name} {item.arguments}]")
        elif item.type == "function_call_output":
            lines.append(f"[{item.name} returned: {str(item.output).strip()[:600] or 'ok'}]")
    prompt = ('The phone call so far, oldest first. "Them" is the other side of the line, "You" is you, '
              "[brackets] are things that happened, not speech.\n\n"
              + ("\n".join(lines) or "(nothing said yet)")
              + (f"\n\nRight now: {now}" if now else "")
              + '\n\nReply with only the words you say next on the call, without a "You:" label or brackets, '
                "or use a tool.")
    return "\n\n".join(system), prompt
