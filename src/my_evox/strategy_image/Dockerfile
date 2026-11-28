# The image strategies' workers run in (D10): Python and its standard library, nothing more, so
# that a strategy imports nothing else. The my_evox package is mounted at run time, read-only.
# Building is the only moment with network access: the containers have none.
FROM python:3.12-slim

ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONIOENCODING=utf-8

# "nobody": a user without any rights.
USER 65534:65534
WORKDIR /tmp
