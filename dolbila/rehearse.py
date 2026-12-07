"""Rehearse the agent against fake front desks, with no phone call placed.

dolbila rehearse                                  # one call to a law-firm receptionist; prints the transcript
dolbila rehearse --all                            # every persona once
dolbila rehearse --persona hardline --persona dispatcher --runs 2 --out results.json

Two workers start under throwaway names: the agent, and a fake desk played by a small model (fakes/
front_desk.py). They meet in a LiveKit room and talk out loud to each other; nothing is dialed and no
telephony account is needed. Each persona is a way calls go wrong: desks that hang up on AI callers, one
that says "mhm" over the agent, one that cuts in mid-sentence. The desk ends the call with a verdict (did she
help, and why), and the agent writes its transcript into a temporary folder.

Needs: LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET and ANTHROPIC_API_KEY. Speech runs on LiveKit
Inference unless DEEPGRAM_API_KEY / CARTESIA_API_KEY / ELEVEN_API_KEY are set.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from . import config  # loads .env

BRIEFS = Path(__file__).parent / "briefs"
PERSONAS = {  # persona -> the brief the agent calls it with
    "direct": "law-firm.md",
    "curt": "law-firm.md",
    "hardline": "law-firm.md",
    "listener": "storage.md",
    "cutter": "storage.md",
    "dispatcher": "locksmith.md",
}
NEEDED = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "ANTHROPIC_API_KEY")
CALL_S = 240  # a rehearsal still going by then has stalled
OWNER = "Alex Morgan"  # invented, as is everything in the rehearsal briefs
END_ROOM = ("import asyncio, sys\nfrom dolbila import config\nfrom livekit import api\n"
            "async def m():\n async with api.LiveKitAPI() as lk:\n"
            "  await lk.room.delete_room(api.DeleteRoomRequest(room=sys.argv[1]))\nasyncio.run(m())")


def start(module: str, env: dict, log: Path) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-m", module, "dev", "--no-reload"], env=env, stdout=log.open("w"),
                            stderr=subprocess.STDOUT, start_new_session=True)


def wait_for(path: Path, text: str, timeout: float, procs: list[subprocess.Popen]) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if path.exists() and text in path.read_text(errors="replace"):
            return True
        if any(p.poll() is not None for p in procs):
            return False
        time.sleep(1)
    return False


MODEL_FAILS = {  # what the agent's log says -> what to tell you
    "authentication_error": "Anthropic refused ANTHROPIC_API_KEY.",
    "credit balance": "the Anthropic account has no credit left.",
    "not_found_error": "Anthropic has no model by the name in CASE_MODEL.",
}


def model_failing(log: Path) -> str:
    """Why the agent's model can't answer, when its log says so: the call would only sit silent."""
    text = log.read_text(errors="replace") if log.exists() else ""
    return next((why for mark, why in MODEL_FAILS.items() if mark in text), "")


def stop(procs: list[subprocess.Popen]) -> None:
    for pr in procs:
        try:
            os.killpg(pr.pid, signal.SIGTERM)
        except OSError:  # already gone
            pass
    for pr in procs:
        try:
            pr.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(pr.pid, signal.SIGKILL)
            except OSError:
                pass


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="dolbila rehearse", description=__doc__.split("\n\n")[0])
    p.add_argument("--persona", action="append", choices=sorted(PERSONAS), help="default: direct")
    p.add_argument("--all", action="store_true", help="every persona")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--out", type=Path, help="write the results as JSON here")
    p.add_argument("--quiet", action="store_true", help="don't print the transcripts")
    a = p.parse_args(argv)
    personas = sorted(PERSONAS) if a.all else (a.persona or ["direct"])
    if missing := [k for k in NEEDED if not os.getenv(k)]:
        sys.exit(f"Missing in .env: {', '.join(missing)}. See .env.example; a rehearsal needs no phone number.")
    if problems := config.key_problems():
        sys.exit("\n".join(["Not started:", *problems]))

    data = Path(tempfile.mkdtemp(prefix="dolbila-rehearse-"))
    (data / "calls").mkdir()
    verdicts = data / "calls" / "fake_desk_verdicts.log"
    tag = uuid.uuid4().hex[:6]
    agent, desk = f"rehearse-{tag}", f"fake-desk-{tag}"  # their own names: no other worker's calls reach them
    env = {**os.environ, "DOLBILA_DATA_DIR": str(data), "AGENT_NAME": agent, "FAKE_DESK_AGENT": desk,
           "DOLBILA_MAX_CALLS_PER_DAY": "0", "PYTHONUNBUFFERED": "1", "DOLBILA_KEYS_CHECKED": "1"}
    env["DOLBILA_KEEP_ENV"] = ",".join(filter(None, [  # .env can't undo these
        os.getenv("DOLBILA_KEEP_ENV", ""), "DOLBILA_DATA_DIR,AGENT_NAME,FAKE_DESK_AGENT,DOLBILA_MAX_CALLS_PER_DAY"]))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # a kill still stops the two workers (finally, below)
    print(f"Starting the agent and the fake desk (logs in {data}) ...", flush=True)
    procs = [start("dolbila.agent", env, data / "agent.log"),
             start("dolbila.fakes.front_desk", env, data / "fake.log")]
    results = []
    try:
        for log in ("agent.log", "fake.log"):
            if not wait_for(data / log, "registered worker", 120, procs):
                sys.exit(f"The {log[:-4]} worker did not start; see {data / log}")
        for persona in personas:
            for run in range(a.runs):
                print(f"Calling the fake desk: {persona} (run {run + 1}) ...", flush=True)
                before = set((data / "calls").glob("20*.md"))
                out = subprocess.run(
                    [sys.executable, "-m", "dolbila.call", "--test", "--fake", desk, "--persona", persona,
                     "--agent", agent, "--brief", str(BRIEFS / PERSONAS[persona]), "--owner-name", OWNER,
                     "--owner-phone", "+15555550142"],
                    env=env, check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
                room = out.split(" to room ", 1)[-1].split(".", 1)[0]
                md, stalled = None, False
                for limit in (CALL_S, 30):
                    end = time.time() + limit
                    while time.time() < end and not md:
                        time.sleep(2)
                        if why := model_failing(data / "agent.log"):
                            sys.exit(f"Stopped: {why} The agent's log: {data / 'agent.log'}")
                        md = next(iter(set((data / "calls").glob("20*_*[0-9].md")) - before), None)
                    if md or stalled:
                        break
                    # The fake desk now and then just stops answering (its model returns nothing): end the
                    # room, so the agent writes the call up and it still counts.
                    stalled = True
                    subprocess.run([sys.executable, "-c", END_ROOM, room], env=env, capture_output=True)
                helped, reason = "", ""
                for _ in range(8):  # a caller who hung up first gets her verdict a few seconds later
                    for line in verdicts.read_text(errors="replace").splitlines() if verdicts.exists() else []:
                        parts = line.split("\t")
                        if len(parts) >= 3 and parts[0] == room:
                            helped, reason = parts[1], parts[2]
                    if reason or stalled:
                        break
                    time.sleep(2)
                row = {"persona": persona, "run": run + 1, "stalled": stalled, "helped": helped == "yes",
                       "verdict": reason or ("(the desk stopped answering)" if stalled else "(no verdict)"),
                       "transcript": str(md or "")}
                results.append(row)
                mark = "helped" if row["helped"] else "did not help"
                print(f"  {persona} #{run + 1}: the desk {mark}. Her verdict: {row['verdict']}", flush=True)
                if md and not a.quiet:
                    time.sleep(1)  # the transcript is written in one go; let it land
                    print("\n" + md.read_text(errors="replace").strip() + "\n", flush=True)
    finally:
        stop(procs)
    done = sum(r["helped"] for r in results)
    print(f"{done} of {len(results)} rehearsal calls ended with the desk helping. No phone call was placed. "
          f"Transcripts: {data / 'calls'}")
    if a.out:
        a.out.write_text(json.dumps({"helped": done, "calls": results, "data": str(data)}, indent=1))


if __name__ == "__main__":
    main()
