FROM ghcr.io/astral-sh/uv:python3.13-trixie-slim AS build
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM python:3.13-slim-trixie
RUN useradd --create-home agent && mkdir /data && chown agent /data
COPY --from=build /app/.venv /app/.venv
USER agent
# Mount a volume at /data to keep past posts.
ENV PATH=/app/.venv/bin:$PATH \
    BLOG_AGENT_HOME=/data \
    BLOG_AGENT_OLLAMA_URL=http://host.docker.internal:11434
EXPOSE 8000
CMD ["blog-agent", "serve", "--host", "0.0.0.0", "--no-open"]
