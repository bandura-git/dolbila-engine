# Setting up Dolbila (for coding agents)

If someone asked you to set up or run Dolbila, follow these steps in order. Ask the person only for the
keys; do everything else yourself.

1. Check `python3 --version` is 3.12 or newer and `uv --version` works. Without uv:
   `curl -LsSf https://astral.sh/uv/install.sh | sh`.
2. `cp .env.example .env` if there is no `.env` yet. Never commit `.env` or print a key back to the person.
3. Ask the person for these four values and write them into `.env`:
   - `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`: from a LiveKit Cloud project
     (https://cloud.livekit.io, free tier is fine), Settings > API keys.
   - `ANTHROPIC_API_KEY`: from https://console.anthropic.com/settings/keys. The account needs a little credit.
4. Run `uv run dolbila rehearse`. It checks the keys first and names any that is wrong; fix that one and run
   again. Success is a transcript and a verdict from the fake front desk. Nothing is dialed.
5. Stop here unless the person wants real calls. For those, follow [docs/real-calls.md](docs/real-calls.md):
   set `OWNER_NAME` and `OWNER_PHONE`, then `uv run dolbila setup telnyx` (or `setup trunk` for another
   carrier). Real calls cost money and ring real people: place one only when the person asks for that call.
6. To call from Claude or another AI chat app, see "From Claude or another AI chat app" in the README.

No-key check that the install works: `uv run dolbila bench`.
