# Multi-stage production Dockerfile for Sharad's Trading Desks
# Targets:
#   - runtime (default): minimal image for strangle-desk
#   - stock-swing: adds pandas, numpy, and yfinance for stock-swing-desk
#   - directional-orb: pandas + numpy runtime for directional-orb-desk
#   - gold-trend: pandas + numpy runtime for gold-trend-desk
#   - itm-buying: pandas + numpy runtime for itm-buying-desk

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


FROM builder-base AS builder-etf
RUN uv sync --frozen --no-dev --no-install-project --no-cache --extra etf && \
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

COPY config.py main.py run_strategy.py ./
COPY kite/ ./kite/
COPY notifications/ ./notifications/
COPY strategy/ ./strategy/
COPY scripts/run_stock_swing_desk.py scripts/run_directional_orb_desk.py scripts/run_gold_trend_desk.py scripts/run_itm_option_buying_desk.py scripts/run_mcx_orb_desk.py ./scripts/

RUN mkdir -p /app/data /app/logs

ENTRYPOINT ["python", "run_strategy.py"]
CMD ["--paper", "--lots", "1", "--poll", "5"]


FROM runtime-base AS stock-swing
COPY --from=builder-etf /app/.venv /app/.venv


FROM runtime-base AS runtime
COPY --from=builder-runtime /app/.venv /app/.venv


FROM runtime AS directional-orb
ENTRYPOINT ["python", "scripts/run_directional_orb_desk.py"]
CMD ["--paper", "--lots", "5", "--orb-end", "09:45", "--poll", "5", "--otm-offset", "100", "--leg-sl-pct", "0.50", "--max-loss", "15000", "--min-adx", "20", "--max-orb-width-pct", "0.65", "--exit-time", "15:15"]


FROM runtime AS gold-trend
ENTRYPOINT ["python", "scripts/run_mcx_orb_desk.py"]
CMD ["--paper", "--commodities", "GOLDM,SILVERM", "--lots", "2", "--orb-start", "auto", "--entry-cutoff", "23:00", "--exit-time", "23:15", "--poll", "5"]


FROM runtime AS itm-buying
ENTRYPOINT ["python", "scripts/run_itm_option_buying_desk.py"]
CMD ["--paper", "--lots", "10", "--itm-offset", "200", "--max-trades", "2", "--order-type", "LIMIT", "--limit-buffer-pct", "0.015", "--entry-cutoff", "15:00", "--exit-time", "15:10", "--poll", "5"]
