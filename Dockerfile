# Multi-stage production Dockerfile for Sharad's NIFTY & MCX Desks
# Targets:
#   - runtime (default): minimal image for strangle-desk
#   - orb-option-seller: runtime for orb-option-seller-desk
#   - mcx-goldm-spread: runtime for mcx-goldm-spread-desk
#   - index-gamma-buyer: runtime for index-gamma-buyer-desk (NIFTY/SENSEX 0-DTE --paper)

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

COPY config.py main.py run_strategy.py ./
COPY kite/ ./kite/
COPY notifications/ ./notifications/
COPY strategy/ ./strategy/
COPY scripts/run_orb_option_seller_desk.py scripts/run_mcx_goldm_spread_desk.py scripts/run_hb_put_seller_desk.py scripts/run_index_gamma_buyer_desk.py ./scripts/

RUN mkdir -p /app/data /app/logs

ENTRYPOINT ["python", "run_strategy.py"]
CMD ["--paper", "--lots", "1", "--poll", "5"]


FROM runtime-base AS runtime
COPY --from=builder-runtime /app/.venv /app/.venv


FROM runtime AS orb-option-seller
ENTRYPOINT ["python", "scripts/run_orb_option_seller_desk.py"]
CMD ["--paper", "--lots", "10", "--poll", "5", "--entry-cutoff", "15:00", "--exit-time", "15:10", "--min-adx", "20"]


FROM runtime AS mcx-goldm-spread
ENTRYPOINT ["python", "scripts/run_mcx_goldm_spread_desk.py"]
CMD ["--paper", "--symbol", "GOLDM", "--lots", "2", "--poll", "60", "--state-file", "/app/data/mcx_goldm_spread_state.json"]


FROM runtime AS hb-put-seller
ENTRYPOINT ["python", "scripts/run_hb_put_seller_desk.py"]
CMD ["--paper", "--max-positions", "12", "--lots", "1", "--otm-pct", "0.05", "--tp-pct", "0.55", "--max-margin-l", "17.0", "--max-spread-pct", "0.03", "--trail-lock-trigger", "0.40", "--trail-lock-floor", "0.15", "--nifty-ema50-gate", "--vix-spike-block", "--vix-max", "20.0", "--check-earnings", "--earnings-avoid-days", "5", "--earnings-exit-days", "2", "--earnings-file", "/app/data/hb_earnings_calendar.json", "--poll", "60", "--state-file", "/app/data/hb_put_seller_state.json", "--universe-file", "/app/data/hb_top50_fno_universe.json"]


FROM runtime AS index-gamma-buyer
ENTRYPOINT ["python", "scripts/run_index_gamma_buyer_desk.py"]
CMD ["--paper", "--symbols", "NIFTY", "SENSEX", "--lots", "1", "--max-dte", "0", "--signal-mode", "DAY_HL_5M", "--scan-start", "12:30", "--entry-cutoff", "14:40", "--strike-offsets", "-2", "-1", "--min-adx", "20", "--spot-exit-ema", "9", "--hard-sl-pct", "0.30", "--max-trades-per-day", "1", "--poll", "5", "--state-file", "/app/data/index_gamma_buyer_state.json"]
