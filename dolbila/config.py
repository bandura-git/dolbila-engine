"""Settings every module shares: where .env is read from and where call data is written."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import find_dotenv, load_dotenv


def load_env() -> None:
    """Read keys from DOLBILA_ENV_FILE, else the nearest .env at or above the current folder."""
    path = os.getenv("DOLBILA_ENV_FILE") or find_dotenv(usecwd=True)
    if path:
        # A parent process (the rehearsal, a check) names what .env must not change: its throwaway worker
        # name above all, so a rehearsal never registers under the name your real worker takes calls on.
        keep = {k: os.environ[k] for k in os.getenv("DOLBILA_KEEP_ENV", "").split(",") if k in os.environ}
        load_dotenv(path, override=True)
        os.environ.update(keep)


load_env()

# Call logs, transcripts and the live progress files. Nothing is written anywhere else.
DATA_DIR = Path(os.getenv("DOLBILA_DATA_DIR") or Path.cwd())
CALLS_DIR = DATA_DIR / "calls"

# The model that talks on the call.
CASE_MODEL = os.getenv("CASE_MODEL", "claude-sonnet-5-5")  # fastest first word in our tests


def key_problems(livekit: bool = True, claude: bool = True) -> list[str]:
    """Ask LiveKit and Anthropic whether the keys in .env work, before any worker starts. A wrong key otherwise
    shows only deep in a worker's log while the call sits silent. Plain sentences, empty when all is well."""
    import asyncio

    problems = []
    if livekit:
        from livekit import api

        async def rooms() -> None:
            async with api.LiveKitAPI() as lk:
                await asyncio.wait_for(lk.room.list_rooms(api.ListRoomsRequest()), 15)

        try:
            asyncio.run(rooms())
        except Exception as e:  # noqa: BLE001  any failure here means the call can't start
            why = "it refused the key" if "401" in str(e) else type(e).__name__
            problems.append(f"LiveKit did not accept LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET ({why}). "
                            "Copy all three again from your LiveKit project's Settings > API keys.")
    if claude:
        import anthropic

        from .llm import no_thinking

        try:  # one token from the model the call uses: a key with no credit or no access to it fails here too
            anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""), timeout=20, max_retries=1,
                                base_url=os.getenv("CALLER_ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
                                ).messages.create(model=CASE_MODEL, max_tokens=1,
                                                  messages=[{"role": "user", "content": "hi"}],
                                                  **no_thinking(CASE_MODEL))
        except anthropic.AuthenticationError:
            problems.append("Anthropic refused ANTHROPIC_API_KEY. Make a new key at "
                            "https://console.anthropic.com/settings/keys and put it in .env.")
        except anthropic.NotFoundError:
            problems.append(f"Anthropic has no model {CASE_MODEL!r} for this key. Fix CASE_MODEL in .env, or "
                            "remove it to use the default.")
        except anthropic.PermissionDeniedError:
            problems.append(f"ANTHROPIC_API_KEY is valid but may not use {CASE_MODEL!r}. "
                            "Check https://console.anthropic.com/settings/limits.")
        except anthropic.BadRequestError as e:  # only a plain "no credit" stops; any other 400 is this check's own fault
            if "credit balance" in str(e).lower():
                problems.append("ANTHROPIC_API_KEY is valid but has no credit left. Add some at "
                                "https://console.anthropic.com/settings/billing.")
        except (anthropic.APIConnectionError, anthropic.APITimeoutError) as e:
            problems.append(f"Could not reach Anthropic to check ANTHROPIC_API_KEY ({type(e).__name__}).")
        except Exception:  # noqa: BLE001  rate limits, overload, anything unclear: the key may well be fine, go on
            pass
    return problems
