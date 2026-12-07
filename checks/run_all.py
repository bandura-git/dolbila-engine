"""Runs every checks/*_check.py, one after another, and says which passed.

uv run checks/run_all.py [--offline]
  -> one line per check (name, OK or FAILED, seconds), the FAIL lines and the end of each that failed, exit 1 if any did.
     --offline is passed on: the checks that ask the real model are skipped (what CI runs).
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    extra = ["--offline"] if "--offline" in sys.argv[1:] else []
    scripts = sorted(HERE.glob("*_check.py"))
    failed = []
    width = max((len(s.stem) for s in scripts), default=0)
    for script in scripts:
        start = time.monotonic()
        r = subprocess.run([sys.executable, str(script), *extra], cwd=HERE.parent, capture_output=True, text=True)
        took = time.monotonic() - start
        ok = r.returncode == 0
        print(f"{script.stem:<{width}}  {'OK' if ok else 'FAILED'}  {took:.1f}s", flush=True)
        if not ok:
            failed.append(script.stem)
            lines = (r.stdout + r.stderr).strip().splitlines()
            shown = [line for line in lines[:-10] if line.startswith(("FAIL", "Traceback"))] + lines[-10:]
            print("\n".join("    " + line[:400] for line in shown), flush=True)
    print(f"\n{len(scripts) - len(failed)} of {len(scripts)} passed" + (f"; failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
