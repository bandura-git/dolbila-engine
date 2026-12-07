# Security

## Reporting a problem

Write to **security@dolbila.com**. Please do not open a public issue for anything that could be used to
place calls someone did not ask for, read someone's transcripts, or get at keys.

Include what you found, how to reproduce it, and what version or commit. You get a reply within three working
days. Please give us 90 days before publishing details, sooner if a fix is out.

Only the latest release gets security fixes.

## What counts

- Getting the agent to dial a number its owner did not ask for, or a blocked number (emergency, premium).
- Getting around the daily call cap, the AI disclosure, or the recording setting from outside the config.
- Reading or changing call data (`calls/`) through the MCP server without its token.
- Leaking keys from `.env` into logs, transcripts or tool results.
- The person on the other end of a call talking the agent into something its brief forbids in a way that
  harms the owner (prompt injection by voice). Send the scenario as a fake line if you can.

## What you should know before running it

- `dolbila mcp` over HTTP places real calls for whoever can reach it. It binds to 127.0.0.1 by default. If you
  expose it, set `DOLBILA_MCP_TOKEN` and put it behind TLS.
- Transcripts are plain files under `calls/`. ID numbers from the brief are masked when a call ends
  (`dolbila/privacy.py`); everything else the other side said is stored as heard. Protect that folder.
- Call audio is not kept unless you set `DOLBILA_RECORD=on`.
- Your speech, model and telephony providers see the audio and text of every call. Read their terms.
- A hooks module named in `DOLBILA_HOOKS` runs with the worker's full access. Only load code you trust.
