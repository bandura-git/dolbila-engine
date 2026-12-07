"""The `dolbila` command.

dolbila rehearse            a full call against a fake front desk; no phone call is placed
dolbila bench               the phone-menu and hold benchmark
dolbila worker dev          the worker that makes calls (dev: one process, logs here; start: production)
dolbila call --to ... --brief FILE
dolbila mcp                 the tools for an AI chat app
dolbila setup telnyx|trunk  wire a phone number to LiveKit
dolbila bridge --to ...     a plain three-way call, no AI on the line
"""

from __future__ import annotations

import runpy
import sys

MODULES = {
    "call": "dolbila.call",
    "rehearse": "dolbila.rehearse",
    "bench": "dolbila.bench.run",
    "mcp": "dolbila.mcp_server",
    "bridge": "dolbila.bridge",
}
SETUP = {"telnyx": "dolbila.setup_telnyx", "trunk": "dolbila.setup_trunk"}


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "help"):
        print(__doc__.strip())
        return
    cmd, rest = args[0], args[1:]
    if cmd == "worker":
        module, rest = "dolbila.agent", rest or ["dev"]
    elif cmd == "setup" and rest and rest[0] in SETUP:
        module, rest = SETUP[rest[0]], rest[1:]
    elif cmd in MODULES:
        module = MODULES[cmd]
    else:
        sys.exit(f"dolbila: unknown command {cmd!r}\n\n{__doc__.strip()}")
    sys.argv = [f"dolbila {cmd}", *rest]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
