# How a call runs

```
dolbila call / dolbila mcp ──dispatch──▶ LiveKit room ◀── worker (dolbila/agent.py)
                                         │
                                         └── SIP trunk ──▶ the phone network
```

1. `dolbila call` or the MCP tool `make_call` checks the number (`safety.py`, hooks) and dispatches a job with
   the brief to the worker through LiveKit.
2. The worker joins the room and dials out over your SIP trunk (`routes.py` picks the trunk and caller ID).
3. Until a person answers, the engine listens: a menu gets keypad tones, hold music gets silence, a
   voicemail box gets a message or a hang-up, as the brief says.
4. With a person on the line, speech-to-text feeds a Claude model, and its reply is spoken by
   text-to-speech. `speech.py` builds both chains with fallbacks, down to LiveKit Inference.
5. When the other side needs the owner in person, the agent says so, rings the owner's phone and joins the
   two (`bridge.py`, `bridge_call.py`).
6. On hang-up the transcript is masked (`privacy.py`) and written to `calls/` (hooks `store_call`).

## Files

| File | What it holds |
|---|---|
| `agent.py` | The worker: call state, instructions, tools (press keys, hold, patch in, hang up), the write-up |
| `speech.py` | STT and TTS chains and their fallbacks |
| `voice_gate.py`, `soft_stop.py`, `turn_end.py` | Whether a sound is speech, when to stop talking, when they have finished |
| `markup.py` | Stage directions in the model's reply that are acted on and never spoken |
| `routes.py` | Which trunk and caller ID a number is dialed from |
| `bridge.py`, `bridge_call.py` | The patch-in and a plain three-way call |
| `safety.py`, `privacy.py`, `hooks.py` | Safe defaults, masking, the interface for whatever runs around the engine |
| `call.py`, `mcp_server.py`, `cli.py` | Ways to start a call |
| `rehearse.py`, `fakes/` | Rehearsals against fake lines; nothing is dialed |
| `bench/` | The phone-menu and hold benchmark |
| `brand.py`, `config.py`, `llm.py` | Names, settings, model helpers |

`agent.py` is one long file on purpose for now: call behavior is easier to follow top to bottom than across
twenty modules. Splitting it is welcome when it comes with checks.

## What is not here

Accounts, sign-up, billing, notifications, inbound number provisioning and the website belong to the hosted
service. They reach the engine only through `hooks.py`.
