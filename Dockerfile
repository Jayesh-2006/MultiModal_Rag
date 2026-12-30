FROM python:3.12.11-slim-bookworm AS dependencies
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
RUN pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126

COPY pyproject.toml ./

RUN --mount=type=cache,target=/root/.cache/pip \
    python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt

FROM dependencies AS sdk
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-deps -e .
CMD ["python"]

FROM dependencies AS development
RUN --mount=type=cache,target=/root/.cache/pip \
    python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['optional-dependencies']['dev']))" > /tmp/dev-requirements.txt \
    && pip install -r /tmp/dev-requirements.txt

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-deps -e .

FROM dependencies AS streamlit
COPY ui/requirements.txt /tmp/streamlit-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/streamlit-requirements.txt

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-deps -e . && pip check

FROM sdk AS base