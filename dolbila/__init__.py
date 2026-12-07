"""Dolbila: an AI phone agent. It dials a number, gets through the menu, waits on hold, talks to the person,
and brings you onto the line only when they need you.

    dolbila rehearse     a full call against a fake front desk, no phone call placed
    dolbila worker dev   the worker that makes calls
    dolbila call ...     place one call
    dolbila mcp          the tools (make_call, call_status, ...) for an AI chat app

The display name lives in brand.py, the safe defaults in safety.py, the extension points in hooks.py.
"""

from . import config  # noqa: F401  first: .env is read before brand.py takes its names from it
from .brand import DISPLAY_NAME, PACKAGE

__all__ = ["DISPLAY_NAME", "PACKAGE"]
