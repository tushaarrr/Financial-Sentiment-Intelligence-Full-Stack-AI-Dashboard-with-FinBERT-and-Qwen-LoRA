# Financial Sentiment Dashboard

Next.js frontend for the Financial Sentiment Intelligence API.

## Run Locally

```bash
npm install
npm run dev
```

Open `http://localhost:3000`.

## Environment

Create `.env.local` when using a non-default backend URL:

```bash
NEXT_PUBLIC_API_URL=http://localhost:8000
```

## Expected Backend

Start the FastAPI backend from the repository root:

```bash
uvicorn api.main:app --reload --port 8000
```
