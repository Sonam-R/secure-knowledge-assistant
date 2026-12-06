# Secure Knowledge Assistant

A Python application that will answer questions over private documents using
Retrieval-Augmented Generation (RAG), with security built in from the start.

**Current milestone: project foundation only.** Configuration, logging, an entry point and tests
are in place. Document ingestion, embeddings, retrieval and LLM integration are not implemented yet.

## Requirements

- Python 3.13 (other recent 3.x versions should also work)

## Setup

Run all commands from the project root.

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Create your local configuration (.env is git-ignored)
cp .env.example .env
```

Edit `.env` if you want to change a setting. Never commit `.env` or put real secrets in `.env.example`.

## Run

```bash
python -m src.main
```

Expected output (timestamp will differ):

```
2026-12-06 12:00:00,000 | INFO     | __main__ | Secure Knowledge Assistant started (env=development)
```

If a required setting is missing or invalid, the app prints which setting is wrong and exits with code 1.

## Test

```bash
python -m pytest
```

## Configuration

Settings are read from environment variables, or from `.env` if present (environment variables win).

| Variable                | Required | Default                      | Description                                      |
| ----------------------- | -------- | ---------------------------- | ------------------------------------------------ |
| `APP_ENV`               | Yes      | -                            | `development`, `staging` or `production`         |
| `APP_NAME`              | No       | `Secure Knowledge Assistant` | Name shown in logs                               |
| `LOG_LEVEL`             | No       | `INFO`                       | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`  |
| `DATA_SOURCE_DIR`       | No       | `data/source`                | Where source documents will be placed            |
| `DATA_PROCESSED_DIR`    | No       | `data/processed`             | Where processed documents will be stored         |
| `DATA_VECTOR_STORE_DIR` | No       | `data/vector_store`          | Where the vector index will be stored            |

Relative data paths are resolved from the project root. Contents of `data/` are git-ignored
because they may hold confidential documents.

## Project structure

```
src/
  config.py          Settings loading and validation
  logging_config.py  Logging setup
  main.py            Application entry point
  ingestion/         (placeholder) document loading - next milestone
  retrieval/         (placeholder) search over documents
  security/          (placeholder) access control and safeguards
tests/               Automated tests
data/                Local documents and indexes (git-ignored contents)
.env.example         Template for local configuration
requirements.txt     Pinned dependencies
pytest.ini           Test runner settings
```
