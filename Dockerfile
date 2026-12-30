FROM python:3.12.11-slim-bookworm AS sdk
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
RUN pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e .
CMD ["python"]

FROM sdk AS development
RUN pip install --no-cache-dir -e ".[dev]"

FROM sdk AS streamlit
COPY ui/requirements.txt /tmp/streamlit-requirements.txt
RUN pip install --no-cache-dir -r /tmp/streamlit-requirements.txt && pip check

FROM sdk AS base
