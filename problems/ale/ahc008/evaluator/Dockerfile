# my-evox: the image of an ALE-Bench-Lite problem's evaluator (see ../../README.md). The evaluator
# calls ALE-Bench, which judges each program in containers of its own, through the Docker socket
# that my-evox gives this container (evaluation.starts_containers in the problem file). libcairo2
# is for cairosvg, which ALE-Bench imports for its visualizations.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libcairo2 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /benchmark
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN chmod +x evaluate.sh
