# The worker that makes calls. Build: docker compose build. Keys come from .env through compose, never the image.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md NOTICE LICENSE ./
COPY dolbila ./dolbila
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH" DOLBILA_DATA_DIR=/data PYTHONUNBUFFERED=1
VOLUME /data
RUN useradd --create-home dolbila && mkdir -p /data && chown dolbila /data
USER dolbila

CMD ["dolbila", "worker", "start"]
