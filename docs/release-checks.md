# Checks before a release

Run all of them on the exact commit that will be pushed.

```bash
uv run ruff check .
```

```bash
uv run checks/run_all.py --offline
```

```bash
uv run dolbila bench
```

Secrets, over every commit:

```bash
docker run --rm -v "$PWD:/repo" ghcr.io/gitleaks/gitleaks:latest git /repo --redact --no-banner
```

Licenses of everything installed. No GPL or AGPL line may appear:

```bash
uv run pip-licenses --format=csv | grep -iE "GPL" | grep -viE "LGPL|MPL"
```

Private data. Every hit must be an invented value (US `555-01xx`, UK `07700 900xxx`, `example.com`):

```bash
git grep -nE "[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}" -- . ':!uv.lock'
```

```bash
git grep -nE "\+[0-9][0-9 ().-]{8,}[0-9]" -- . ':!uv.lock'
```

Dependencies. `uv.lock` is resolved up to the `exclude-newer` date in `pyproject.toml`. To move to newer
packages, move that date and the upper bounds beside it, run `uv lock`, then everything on this page.

With keys, once: a rehearsal (`uv run dolbila rehearse`) and the checks without `--offline`.
