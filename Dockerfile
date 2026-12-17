FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
RUN uv sync --frozen --no-dev --extra studio

COPY packs/public/ ./packs/public/
COPY schemas/ ./schemas/

EXPOSE 8000
CMD ["uv", "run", "storyforge", "studio", "--host", "0.0.0.0", "--port", "8000"]
