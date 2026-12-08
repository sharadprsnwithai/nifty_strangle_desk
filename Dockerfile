# Multi-stage production Dockerfile for Sharad's NIFTY Desks
# Targets:
#   - runtime (default): minimal image for strangle-desk
#   - directional-orb: pandas + numpy runtime for directional-orb-desk

FROM python:3.12-slim-bookworm AS builder-base

ENV PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=0 \
    UV_LINK_MODE=copy

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/

WORKDIR /app
COPY pyproject.toml uv.lock ./


FROM builder-base AS builder-runtime
RUN uv sync --frozen --no-dev --no-install-project --no-cache && \
    find /app/.venv -type d \( -name "tests" -o -name "test" -o -name "__pycache__" \) -prune -exec rm -rf {} + && \
    find /app/.venv \( -name "*.pyi" -o -name "*.pyc" -o -name "*.pyo" \) -delete


FROM python:3.12-slim-bookworm AS runtime-base

ENV TZ=Asia/Kolkata \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH"

RUN apt-get update && \
    apt-get install -y --no-install-recommends tzdata ca-certificates && \
    ln -fs /usr/share/zoneinfo/$TZ /etc/localtime && \
    dpkg-reconfigure --frontend noninteractive tzdata && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY config.py main.py run_strategy.py run_etf_rotation.py ./
COPY etf_rotation_desk/ ./etf_rotation_desk/
COPY kite/ ./kite/
COPY notifications/ ./notifications/
COPY stock_orb_buyer_desk/ ./stock_orb_buyer_desk/
COPY strategy/ ./strategy/
COPY scripts/run_directional_orb_desk.py scripts/run_orb_option_seller_desk.py scripts/run_stock_orb_buyer_desk.py ./scripts/

RUN mkdir -p /app/data /app/logs

ENTRYPOINT ["python", "run_strategy.py"]
CMD ["--paper", "--lots", "1", "--poll", "5"]


FROM runtime-base AS runtime
COPY --from=builder-runtime /app/.venv /app/.venv


FROM runtime AS directional-orb
ENTRYPOINT ["python", "scripts/run_directional_orb_desk.py"]
CMD ["--paper", "--lots", "5", "--orb-end", "09:45", "--poll", "5", "--otm-offset", "100", "--leg-sl-pct", "0.50", "--max-loss", "15000", "--min-adx", "20", "--max-orb-width-pct", "0.65", "--exit-time", "15:15"]


FROM runtime AS etf-rotation
ENTRYPOINT ["python", "run_etf_rotation.py"]
CMD ["--daemon", "--hour", "20"]


FROM runtime AS orb-option-seller
ENTRYPOINT ["python", "scripts/run_orb_option_seller_desk.py"]
CMD ["--paper", "--lots", "10", "--poll", "5", "--entry-cutoff", "15:00", "--exit-time", "15:10", "--min-adx", "20"]


FROM runtime AS stock-orb-buyer
ENTRYPOINT ["python", "scripts/run_stock_orb_buyer_desk.py"]
CMD ["--paper", "--lots", "1", "--max-concurrent", "5", "--target-pct", "0.50", "--sl-pct", "0.10", "--poll", "5", "--candle-buffer", "5", "--entry-cutoff", "15:00", "--exit-time", "15:10", "--min-adx", "20"]

FROM runtime AS kronos-forecast
COPY ml/ ./ml/
COPY scripts/run_kronos_forecast.py ./scripts/
ENTRYPOINT ["python", "scripts/run_kronos_forecast.py"]
CMD ["--daemon", "--notify", "--engine", "auto"]
