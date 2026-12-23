FROM python:3.13-slim

RUN pip install --no-cache-dir pytest==8.3.5 \
    && useradd --create-home --shell /bin/bash sandbox

USER sandbox
WORKDIR /workspace
