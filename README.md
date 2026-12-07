# Dolbila

An AI phone agent that makes your calls for you.
It gets through the phone menu, waits on hold, and talks to the person who answers.
It brings you onto the line only when they need you.

Don't want to run it yourself? The hosted version is at https://www.dolbila.com.

<!-- DEMO: a 60-second recording of `dolbila rehearse` (terminal + audio) goes here. -->

## Try it without a phone call

A rehearsal runs a full call against a fake front desk. Two workers talk out loud to each other in a LiveKit
room. Nothing is dialed, and you need no telephony account: a LiveKit project (the free tier works) and an
Anthropic API key.

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/)
(`curl -LsSf https://astral.sh/uv/install.sh | sh`). Then:

```bash
git clone https://github.com/bandura-git/dolbila-engine.git
cd dolbila-engine
cp .env.example .env
```

Fill in `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` and `ANTHROPIC_API_KEY`, then:

```bash
uv run dolbila rehearse
```

The first run installs everything (a minute or two), then checks your keys and says plainly if one is wrong.
You get the transcript and the desk's verdict: did she help, and why. `--all` plays every persona, including
a desk that hangs up on AI callers and one that cuts in mid-sentence.

The benchmark baselines need no keys at all:

```bash
uv run dolbila bench
```

## Real calls

You need a phone number on a SIP trunk. `dolbila setup telnyx` wires a Telnyx number to LiveKit and writes the
trunk into `.env`; `dolbila setup trunk` registers any other trunk. Also set `OWNER_NAME` and `OWNER_PHONE`
(your mobile, the one that rings when you are patched in). Step by step: [docs/real-calls.md](docs/real-calls.md).

Start the worker in one terminal and leave it running:

```bash
uv run dolbila worker dev
```

Place a call from a second terminal, in the same folder:

```bash
uv run dolbila call --to +15555550142 --brief dolbila/briefs/dentist.md
```

The brief is a Markdown file: the goal, the facts the other side will ask for, what the agent may agree to.
The transcript lands in `calls/`. Or run the worker in a container: `docker compose up`.

### From Claude or another AI chat app

`dolbila mcp` serves the tools (make a call, status, guide a live call, hang up, transcripts) over MCP. Add
`DOLBILA_WORKER=auto` to `.env` so the server starts the worker itself, then, from the clone's folder:

```bash
claude mcp add dolbila -- uv run --directory "$PWD" dolbila mcp
```

For Claude Desktop, add this to `claude_desktop_config.json` (use your clone's full path; if Desktop can't
find `uv`, give its full path from `which uv`):

```json
{"mcpServers": {"dolbila": {"command": "uv", "args": ["run", "--directory", "/full/path/to/dolbila-engine", "dolbila", "mcp"]}}}
```

Then ask: "Call +1 555 555 0142 and book a cleaning for next week."

Using [OpenClaw](https://github.com/openclaw/openclaw)? `openclaw skills install ./integrations/openclaw/dolbila`,
then follow its setup: [integrations/openclaw/dolbila/SKILL.md](integrations/openclaw/dolbila/SKILL.md).

Before your first real call, read [ACCEPTABLE_USE.md](ACCEPTABLE_USE.md).

## Which AI it uses

Two parts, and you choose each one.

- **The app you ask in.** Any AI chat app that runs MCP servers: Claude Code, Claude Desktop,
  OpenClaw and others. Use it on the plan you already have, a subscription or an API key. Dolbila never
  sees that account.
- **The agent on the phone.** An Anthropic API key runs it. Add an OpenAI API key and set
  `DOLBILA_VOICE=gpt-live` to have GPT-Live speak on English calls. The benchmark plays any model behind an
  OpenAI-compatible endpoint (`dolbila bench --model openai:<id>`).

## Safe by default

| Default | Setting |
|---|---|
| The agent never claims to be human: asked, it says it is an AI assistant and who it is calling for. `DOLBILA_DISCLOSE_AI=on` also says it in every call's first line | `DOLBILA_DISCLOSE_AI`, `DOLBILA_DISCLOSURE` |
| Call audio is not recorded | `DOLBILA_RECORD`, `DOLBILA_RECORDING_CONSENT` |
| 20 calls a day | `DOLBILA_MAX_CALLS_PER_DAY` |
| Emergency, crisis and premium-rate numbers are never dialed | `DOLBILA_ALLOW_PREMIUM`, `DOLBILA_BLOCKLIST` |
| "Don't call again" is remembered per number | built in |

These lower the chance of a bad call. They do not make a call lawful where you are.

## Benchmark: phone menus and holds

`dolbila bench` plays 20 scripted lines (12 phone trees, 8 holds) as text. A model reads what is heard and
answers with one action: press keys, say something, wait, or hang up. A call scores 0 if the goal is missed,
otherwise 100 minus 15 per mistake and 3 per extra action.

| Player | Solved | Score | Mistakes | Seconds per action |
|---|---|---|---|---|
| Scripted solution | 20/20 | 100.0 | 0 | |
| Naive dialer (press 0, say hello) | 6/20 | 27.4 | 37 | |
| claude-haiku-5-5 | 60/60 | 97.2 | 9 | 1.30 |
| claude-sonnet-5-5 | 60/60 | 98.3 | 6 | 1.46 |
| claude-opus-5-5 | 60/60 | 100.0 | 0 | 1.85 |
| gpt-5.5 | 60/60 | 100.0 | 0 | 1.51 |

Run on 2026-11-12, benchmark v0.1, 3 runs per model. Claude models ran at effort `low`; gpt-5.5 ran through
the OpenAI-compatible player at its default settings, which also forces a tool call on every turn, so the
rows are not a like-for-like comparison. Reproduce it:

```bash
uv run dolbila bench --model claude-haiku-5-5 --runs 3
```

`--model openai:<id>` plays any model behind an OpenAI-compatible endpoint.

What it does not measure, so read the table with that in mind:

- **Audio.** No speech recognition errors, no accents, no bad lines, no keypad tones lost in transit.
- **Timing.** Nothing about talking over people, or how long a reply takes to be spoken.
- **Conversation.** It stops when a person picks up. What the agent then says is not scored.
- **Variety.** 20 lines written by us, one fixed prompt. Real phone systems are stranger.
- **Headroom.** Current large models solve every line. Today it separates a naive dialer from a model, and
  counts the mistakes made on the way. Harder lines are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

More in [docs/benchmark.md](docs/benchmark.md).

## How it is built

A [LiveKit Agents](https://github.com/livekit/agents) worker dials out over SIP. Speech-to-text, a Claude
model and text-to-speech run as a chain with fallbacks. The engine handles menus, holds, voicemail, turn
taking and the patch-in. Everything a service would add around it (accounts, billing, notifications) goes
through a small hooks interface, so the engine stays single-user and readable. See
[docs/architecture.md](docs/architecture.md) and [docs/hooks.md](docs/hooks.md).

## Limits

- English is the tested path. Ukrainian and Russian exist and are rougher.
- The person the call is for is "he" or "she" (`OWNER_PRONOUNS`). Other pronouns are not supported yet.
- Tested on macOS (Apple silicon) and Linux, Python 3.12.
- You pay your own LiveKit, model, speech and telephony bills. Each transcript ends with what the model cost.

## Checks

```bash
uv run checks/run_all.py --offline
```

No keys, no network, no call. Without `--offline` and with an Anthropic key, some checks also replay
situations against the real model.

## License

Code: [Apache-2.0](LICENSE). Third-party notices: [NOTICE](NOTICE).
The name "Dolbila" is not part of that license: [TRADEMARK.md](TRADEMARK.md).
Contributions need a signed [CLA](CLA.md). Security reports: [SECURITY.md](SECURITY.md).
