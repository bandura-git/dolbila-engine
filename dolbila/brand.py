"""The project's names, in one place. Change them here (or with DOLBILA_DISPLAY_NAME) and nowhere else.

The code is Apache-2.0; the names are not (see TRADEMARK.md). A fork must set its own names here.
"""

from __future__ import annotations

import os

# What people see: log lines, tool descriptions, the patch-in text, docs generated from code.
DISPLAY_NAME = os.getenv("DOLBILA_DISPLAY_NAME", "Dolbila")
# The Python package. Lowercase, no spaces.
PACKAGE = "dolbila"
# The default LiveKit worker name: not the hosted service's own, so a worker run on its keys never takes its calls.
WORKER_NAME = os.getenv("AGENT_NAME", "dolbila-engine")
# The hosted service run by the maintainers. Self-hosted installs never talk to it.
HOSTED_URL = "https://www.dolbila.com"
# The first name the agent gives when names are traded on a call ("This is Lisa, calling for ...").
DEFAULT_AGENT_NAME = os.getenv("DOLBILA_AGENT_NAME", "Lisa")
