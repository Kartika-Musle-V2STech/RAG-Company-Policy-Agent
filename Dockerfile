# Stage 1: Builder - Install dependencies
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS builder

# Build settings for uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Sync dependencies only (no dev, no project install yet)
# Using BuildKit cache mounts for faster rebuilds
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-dev

# Copy project files
COPY ./pyproject.toml ./uv.lock ./
COPY ./langgraph.json ./
COPY ./src ./src/
COPY ./scripts ./scripts/

# Install project into the venv
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# Stage 2: Runtime - Minimal production image
FROM python:3.11-slim-bookworm

# Install runtime dependencies
RUN apt-get update && apt-get install -y \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy built venv and project from builder
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY --from=builder /app/scripts /app/scripts
COPY --from=builder /app/langgraph.json /app/langgraph.json

# Add venv to PATH
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

# Run as root to allow volume mounts with any user permissions
# Mounted volumes will use host user permissions

# Define volumes for persistent data
VOLUME ["/app/data", "/app/pdfs", "/app/vector_db"]

# Expose LangGraph ports
EXPOSE 8123 2024

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8123/health || exit 1

# Default command: Start LangGraph dev server
CMD ["langgraph", "dev", "--host", "0.0.0.0", "--port", "2024"]


#command when made changes any
#DOCKER_BUILDKIT=1 docker build -t rag-project .
#docker stop rag-project && docker rm rag-project
#docker run -d --name rag-project -p 2024:2024 -v "$PWD/data:/app/data" -v "$PWD/.env:/app/.env" --network host rag-project