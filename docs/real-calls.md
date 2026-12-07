# Real calls

Read [ACCEPTABLE_USE.md](../ACCEPTABLE_USE.md) first. A real call rings a real person.

## What you need

- A LiveKit project (cloud or self-hosted) with SIP enabled.
- A phone number on a SIP trunk. Telnyx is the path that is scripted; any trunk LiveKit can register works.
- An Anthropic API key. Speech keys are optional: without them speech runs on LiveKit Inference.

## Setup

Put `TELNYX_API_KEY` and the LiveKit keys in `.env`, then list your numbers:

```bash
uv run dolbila setup telnyx
```

Wire one of them. This writes the trunk ID into `.env`. It refuses to move a number that is already in use
unless you pass `--force`.

```bash
uv run dolbila setup telnyx --number +15555550100
```

Another carrier: `uv run dolbila setup trunk --help`.

Set `OWNER_NAME`, `OWNER_PHONE` and `OWNER_PRONOUNS` in `.env`.

## Run

```bash
uv run dolbila worker dev
```

```bash
uv run dolbila call --to +15555550142 --brief my-brief.md
```

Or in a container:

```bash
docker compose up
```

```bash
docker compose run --rm worker dolbila call --to +15555550142 --brief /data/my-brief.md
```

## Writing a brief

A Markdown file. Say who you are calling and why, every fact they will ask for (name on the account, dates,
reference numbers), what the agent may agree to and what it must refuse, and whether to leave a voicemail.
The four files in `dolbila/briefs/` are examples.

## From an AI chat app

`uv run dolbila mcp` speaks MCP over stdio. Add it to your client as a local server (the README has the exact lines for Claude Code and Claude Desktop). To serve it over HTTP,
set `PORT` and a long random `DOLBILA_MCP_TOKEN`, keep it behind TLS, and remember that anyone who has the URL
can place calls on your number.

## Recording

Off. `DOLBILA_RECORD=on` keeps a stereo file beside the transcript, and the agent then tells the other side
the call may be recorded. `DOLBILA_RECORDING_CONSENT=obtained` drops that line: use it only when you really
have everyone's consent another way.
