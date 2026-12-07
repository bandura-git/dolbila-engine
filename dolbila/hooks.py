"""The seams between the call engine and whatever runs around it.

Out of the box the engine is single-user: one owner from .env, plain files on disk, nothing sent anywhere.
A service built on top (accounts, billing, notifications, a different model provider) subclasses Hooks and
registers it, without touching the engine:

    from dolbila import hooks

    class Mine(hooks.Hooks):
        async def call_ended(self, call, transcript, *, inbound, recorded):
            await my_queue.put(call.log_name)

    hooks.use(Mine())

or names it in the environment: DOLBILA_HOOKS=mypackage.mymodule:Mine
"""

from __future__ import annotations

import importlib
import json
import os
import re
from pathlib import Path
from typing import Any

from . import brand, privacy, safety

INDEX_HEAD = ("# Call log\n\n| When | Number | Purpose | Min | Outcome | Transcript |\n"
              "|---|---|---|---|---|---|\n")


def _last10(n: str) -> str:
    return re.sub(r"\D", "", n or "")[-10:]


class Hooks:
    """Single-user defaults. Every method may be overridden; none is required."""

    # --- who the call is for ---------------------------------------------------------------------
    def agent_name(self, name: object = None) -> str:
        """The first name the agent gives on calls."""
        name = re.sub(r"[^\w '\-]", "", str(name or "")).strip()[:20]
        return name or brand.DEFAULT_AGENT_NAME

    def owner_for_number(self, dialed: str) -> dict | None:
        """Inbound: whose number was rung. Keys used: id, name, phone, pronouns, agent_name, disclose_ai,
        disclose. Single-user: the owner in .env, whatever number rang."""
        return None

    def is_own_number(self, number: str) -> bool:
        """A number this install calls from: it never makes the owner's phone ring (a test, or a loop)."""
        own = (os.getenv("TELNYX_NUMBER", ""), os.getenv("EU_CALLER_ID", ""), os.getenv("ZADARMA_CALLER_ID", ""))
        return bool(_last10(number)) and _last10(number) in {_last10(n) for n in own if n}

    # --- policy ----------------------------------------------------------------------------------
    def refuse_call(self, to: str, data_dir: Path, meta: dict) -> str:
        """Why this call must not be dialed, or "". Default: the blocklist, the daily cap (safety.py) and the
        numbers that asked not to be called again."""
        if self.is_do_not_call(to, data_dir):
            return "this number asked not to be called again (calls/do-not-call.txt)"
        return safety.refuse(to, data_dir)

    def call_dialed(self, to: str, data_dir: Path, meta: dict) -> None:
        """A call is about to be dialed: count it."""
        safety.count_call(data_dir)

    def records_audio(self, call: Any, test: bool) -> bool:
        """Keep this call's audio? Default: only with DOLBILA_RECORD=on, never on rehearsals."""
        return safety.record() and not test

    def may_text_owner(self, call: Any) -> bool:
        """Text the owner the patch-in notice? They must have agreed to texts from DOLBILA_SMS_FROM."""
        return os.getenv("DOLBILA_TEXT_OWNER", "").strip().lower() in ("1", "on", "true", "yes")

    def never_call_again(self, call: Any, number: str, data_dir: Path) -> None:
        """They asked not to be called again: remember it. Default: a line in calls/do-not-call.txt."""
        f = data_dir / "calls" / "do-not-call.txt"
        f.parent.mkdir(parents=True, exist_ok=True)
        if number not in (f.read_text().split() if f.exists() else []):
            with f.open("a") as fh:
                fh.write(number + "\n")

    def is_do_not_call(self, number: str, data_dir: Path) -> bool:
        f = data_dir / "calls" / "do-not-call.txt"
        try:
            return _last10(number) in {_last10(n) for n in f.read_text().split()}
        except OSError:
            return False

    # --- what is kept ----------------------------------------------------------------------------
    def mask(self, text: str, brief: str, rules: list | None = None) -> str:
        """Applied to everything written to disk once a call ends. Default: ID numbers given in the brief."""
        return privacy.mask(text, brief, rules)

    def mask_rules(self, brief: str) -> list:
        return privacy.rules(brief)

    def store_call(self, home: Path, call: Any, md: str, row: dict, history: dict | None, brief: str,
                   history_name: str) -> Path:
        """Write a finished call. Default: <home>/<name>.md, its history as JSON, one row in INDEX.md."""
        home.mkdir(parents=True, exist_ok=True)
        out = home / f"{call.log_name}.md"
        out.write_text(md)
        if history is not None and history_name:
            (home / history_name).write_text(json.dumps(history, indent=2, default=str))
        index = home / "INDEX.md"
        if not index.exists():
            index.write_text(INDEX_HEAD)
        with index.open("a") as fh:
            fh.write(f"| {row['when']} | {row['number']} | {row['purpose']} | {row['min']} | {row['outcome']} | "
                     f"[{call.log_name}.md]({call.log_name}.md) |\n")
        return out

    # --- after the call --------------------------------------------------------------------------
    async def call_ended(self, call: Any, transcript: Path, *, inbound: bool, recorded: bool) -> None:
        """The call is written up. A service notifies, bills or reviews here. Default: nothing."""


_hooks: Hooks = Hooks()


def get() -> Hooks:
    return _hooks


def use(h: Hooks) -> None:
    global _hooks
    _hooks = h


def _from_env() -> None:
    spec = os.getenv("DOLBILA_HOOKS", "").strip()
    if not spec:
        return
    mod, _, attr = spec.partition(":")
    obj = getattr(importlib.import_module(mod), attr or "Hooks")
    use(obj() if isinstance(obj, type) else obj)


_from_env()
