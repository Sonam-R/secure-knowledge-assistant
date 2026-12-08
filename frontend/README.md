# Web UI (Next.js)

Minimal chat UI for `POST /ask`.

## Run

1. **Backend** (from `backend/`): enable CORS and start the API.

   ```bash
   cd ../backend
   # In repo-root .env or backend/.env:
   # API_CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000

   python -m scripts.run_api
   ```

2. **Frontend**:

   ```bash
   cd frontend
   cp .env.example .env.local
   npm install
   npm run dev
   ```

3. Open **http://localhost:3000**, paste your API key (`python -m scripts.generate_api_key …`), and ask questions.

The key is stored in **session storage** for this tab only (demo use).