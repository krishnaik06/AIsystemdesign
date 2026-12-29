# a small Linux with Python already installed
FROM python:3.12-slim

# uv, the same tool that we have used in the whole project
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv

WORKDIR /app

# first only the list of libraries: if it has not changed, Docker will not install them agai
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# then our own code
COPY . .

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "python", "-m", "app.cli", "serve", "--host", "0.0.0.0"]
