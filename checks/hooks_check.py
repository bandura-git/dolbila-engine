"""The seams in hooks.py: the single-user defaults, and swapping in your own with hooks.use() or DOLBILA_HOOKS.

uv run checks/hooks_check.py
  -> one line per check, then "HOOKS OK" with exit 0, or "HOOKS BROKEN (...)" with exit 1.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import _helpers

os.environ.update({"TELNYX_NUMBER": "+15555550100", "EU_CALLER_ID": "+447700900123"})
for k in ("ZADARMA_CALLER_ID", "DOLBILA_RECORD", "DOLBILA_TEXT_OWNER", "DOLBILA_BLOCKLIST", "DOLBILA_MAX_CALLS_PER_DAY"):
    os.environ.pop(k, None)

from dolbila import brand, hooks  # noqa: E402

failed: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail and not ok else ''}")
    if not ok:
        failed.append(name)


data = Path(tempfile.mkdtemp(prefix="dolbila-hooks-"))
h = hooks.get()
check("the default hooks are the plain Hooks", type(h) is hooks.Hooks)

# --- who the call is for ------------------------------------------------------------------------------
check("agent_name: the brand default when none is given", h.agent_name() == brand.DEFAULT_AGENT_NAME)
check("agent_name: a name is cleaned and kept short", h.agent_name("<Robin>!") == "Robin"
      and len(h.agent_name("x" * 50)) == 20)
check("owner_for_number: single-user, nobody else", h.owner_for_number("+15555550100") is None)
check("is_own_number: the numbers this install calls from, any format",
      h.is_own_number("(555) 555-0100") and h.is_own_number("+447700900123"))
check("  ... and nothing else", not h.is_own_number("+15555550142") and not h.is_own_number(""))

# --- policy -------------------------------------------------------------------------------------------
check("refuse_call: an ordinary number is fine", h.refuse_call("+15555550142", data, {}) == "")
check("refuse_call: goes through safety (emergency numbers)", "emergency" in h.refuse_call("911", data, {}))
h.never_call_again(None, "+15555550142", data)
h.never_call_again(None, "+15555550142", data)
check("never_call_again: remembered once", (data / "calls" / "do-not-call.txt").read_text().split() == ["+15555550142"])
check("  ... and refuse_call then refuses it, in any format",
      h.is_do_not_call("555-555-0142", data) and "not to be called again" in h.refuse_call("15555550142", data, {}))
for _ in range(3):
    h.call_dialed("+15555550150", data, {})
check("call_dialed counts toward the daily cap", hooks.safety.calls_today(data) == 3)
check("records_audio: off by default", not h.records_audio(None, False))
os.environ["DOLBILA_RECORD"] = "on"
check("  ... on with DOLBILA_RECORD=on, never on a rehearsal", h.records_audio(None, False) and not h.records_audio(None, True))
os.environ.pop("DOLBILA_RECORD")
check("may_text_owner: off by default", not h.may_text_owner(None))
os.environ["DOLBILA_TEXT_OWNER"] = "on"
check("  ... on with DOLBILA_TEXT_OWNER=on", h.may_text_owner(None))
os.environ.pop("DOLBILA_TEXT_OWNER")

# --- what is kept -------------------------------------------------------------------------------------
call = SimpleNamespace(log_name="sample_090000_15555550142")
row = {"when": "Mon 09:00", "number": "+15555550142", "purpose": "Ask the hours", "min": 2, "outcome": "done"}
home = data / "calls"
out = h.store_call(home, call, "# Ask the hours\n", row, {"items": []}, "", "history.json")
index = (home / "INDEX.md").read_text()
check("store_call writes the call, its history and one index row",
      out.read_text() == "# Ask the hours\n" and (home / "history.json").exists()
      and index.startswith(hooks.INDEX_HEAD) and index.count("Ask the hours") == 1)
check("call_ended does nothing by default", asyncio.run(h.call_ended(call, out, inbound=False, recorded=False)) is None)


# --- swapping in your own -----------------------------------------------------------------------------
class Mine(hooks.Hooks):
    def refuse_call(self, to, data_dir, meta):
        return "not on weekends" if meta.get("weekend") else super().refuse_call(to, data_dir, meta)


hooks.use(Mine())
check("hooks.use() swaps in a custom one", isinstance(hooks.get(), Mine))
check("  ... its override is used", hooks.get().refuse_call("+15555550199", data, {"weekend": True}) == "not on weekends")
check("  ... and what it doesn't override keeps the defaults", "emergency" in hooks.get().refuse_call("911", data, {}))
hooks.use(hooks.Hooks())
check("  ... and the defaults can be put back", type(hooks.get()) is hooks.Hooks)

mod = Path(tempfile.mkdtemp(prefix="dolbila-hooks-mod-"))
(mod / "my_hooks.py").write_text("from dolbila import hooks\n\n"
                                 "class Mine(hooks.Hooks):\n    def agent_name(self, name=None):\n        return 'Kim'\n\n"
                                 "INSTANCE = Mine()\n")
probe = "from dolbila import hooks; print(type(hooks.get()).__name__, hooks.get().agent_name())"
for spec, want in (("my_hooks:Mine", "Mine Kim"), ("my_hooks:INSTANCE", "Mine Kim"), ("", "Hooks Dolbila")):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(mod), str(_helpers.ROOT)]), "DOLBILA_HOOKS": spec}
    r = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, cwd=mod)
    got = (r.stdout.strip().splitlines() or [r.stderr.strip()[-200:]])[-1]
    want = want.replace("Dolbila", brand.DEFAULT_AGENT_NAME)
    check(f"DOLBILA_HOOKS={spec or '(unset)'} gives {want}", got == want, got)

print("HOOKS OK" if not failed else f"HOOKS BROKEN ({', '.join(failed)})")
sys.exit(1 if failed else 0)
