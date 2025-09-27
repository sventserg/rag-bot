FROM python:3.11

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/lists/*

RUN pip install --no-cache-dir poetry

COPY pyproject.toml poetry.lock ./

RUN poetry config virtualenvs.create false && poetry install --no-interaction --no-ansi

COPY . .

ENV TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1

RUN echo "hosts: files dns" > /etc/nsswitch.config

RUN ["poetry", "run", "python", "create_index.py"]

CMD ["poetry", "run", "python", "rag-bot.py"]