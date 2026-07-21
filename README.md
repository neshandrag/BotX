# Transformer Chatbot

A conversational AI chatbot built on a pretrained transformer language model
([Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct),
run locally via Hugging Face `transformers`), with a FastAPI backend and a
React (Vite) frontend.

## Structure

- `backend/` — FastAPI server that loads the transformer model and exposes a
  `/chat` endpoint. Keeps per-session conversation history in memory.
- `frontend/` — React chat UI (Vite dev server).

## Backend setup

```bash
cd backend
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

The first request downloads the model weights from Hugging Face (~1GB) and
caches them under `~/.cache/huggingface`. Swap the model by setting the
`MODEL_NAME` environment variable, e.g.:

```bash
set MODEL_NAME=TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

Any instruction-tuned causal LM on Hugging Face that supports
`apply_chat_template` should work as a drop-in replacement.

## Frontend setup

```bash
cd frontend
npm install
npm run dev
```

Open the printed local URL (default `http://localhost:5173`). The frontend
calls the backend at `http://localhost:8000`.

## How it works

- The backend keeps a short rolling conversation history per `session_id`
  (returned to the client on the first request, then sent back on
  subsequent ones) and feeds it through the model's chat template so the
  bot has multi-turn context.
- Generation uses sampling (`temperature=0.7`, `top_p=0.9`) with a
  256-token cap per reply; tune these in `backend/main.py`.
- `/reset` clears a session's history.

## Notes on scaling this up

- CPU inference works for small models (0.5B–1.1B params) but is slow;
  install a CUDA build of `torch` and a GPU for anything larger.
- The in-memory session store is for local development — swap in Redis or
  a database for a multi-process/production deployment.
- For better answer quality, swap in a larger instruct model (e.g. a 3B–8B
  Llama/Mistral/Qwen variant) once you have the compute for it.
