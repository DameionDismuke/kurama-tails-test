FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install -r requirements.txt \
    && python -m pip check

RUN groupadd --gid 10001 kurama \
    && useradd --uid 10001 \
       --gid 10001 \
       --create-home kurama \
    && mkdir -p /app/.adk \
    && chown -R kurama:kurama /app

COPY --chown=kurama:kurama kurama/ ./kurama/
COPY --chown=kurama:kurama tests/ ./tests/
COPY --chown=kurama:kurama mcp_server.py mcp_client.py ./

USER kurama

CMD ["python", "-m", "kurama.grounded_generation", "--help"]
