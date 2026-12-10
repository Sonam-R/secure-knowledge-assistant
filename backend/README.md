# Backend (Python API)

Run commands from **`backend/`** (or set `PYTHONPATH` to this directory).

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

cp .env.example ../.env   # or cp .env.example .env — see src/config.py env load order
python -m scripts.run_api
python -m pytest

# Assignment acceptance (canonical — see ../docs/assignment-test-results.md)
python -m pytest tests/test_assignment_evaluation.py tests/test_assignment_office_hours_injection.py -v
```

Monorepo layout: `../frontend/` (Next.js), `../docs/`, `../docker-compose.yml`.