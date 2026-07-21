# Conversational AI Chatbot — Project Plan & Tech Stack

## 1. Objective

Build a conversational AI chatbot powered by a **transformer-based language
model**, with a web interface for chatting and a backend API that serves
the model. The goal was a working, explainable, end-to-end system: UI →
API → transformer model → generated reply → back to UI, with multi-turn
memory.

## 2. Tech Stack (complete)

| Layer | Technology | Version | Purpose |
|---|---|---|---|
| Frontend | React | 19.x | Chat UI (component state, rendering messages) |
| Frontend build tool | Vite | 6.x | Dev server + bundler for the React app |
| Frontend language | JavaScript (JSX) | — | UI component code |
| HTTP client | Fetch API (browser built-in) | — | Frontend → backend calls |
| Backend framework | FastAPI | 0.115.0 | REST API server (`/chat`, `/reset`, `/health`) |
| ASGI server | Uvicorn | 0.30.6 | Runs the FastAPI app |
| Data validation | Pydantic | 2.9.2 | Request/response schema validation in FastAPI |
| ML framework | PyTorch | ≥2.6.0 | Tensor computation, runs the model's forward pass |
| Model library | Hugging Face `transformers` | ≥4.46.0 | Loads the pretrained transformer, tokenizer, chat templating, text generation |
| Acceleration | Hugging Face `accelerate` | ≥0.34.0 | Efficient model loading/device placement |
| Language model | **Qwen2.5-0.5B-Instruct** (Qwen team / Alibaba) | — | The actual transformer doing the "thinking" — decoder-only, instruction-tuned |
| Runtime | Python | 3.13 | Backend language |
| Package manager (frontend) | npm | 11.x | JS dependency management |
| Package manager (backend) | pip (in a `venv`) | — | Python dependency management, isolated per project |

**Everything runs locally** — no external API keys, no cloud LLM calls. The
model weights are downloaded once from the Hugging Face Hub and cached
locally (`~/.cache/huggingface`).

## 3. Architecture

```
┌────────────────┐        HTTP (JSON, fetch)        ┌─────────────────────┐
│  React frontend │ ───────────────────────────────▶ │   FastAPI backend    │
│  (Vite, :5173)  │ ◀─────────────────────────────── │   (Uvicorn, :8000)   │
└────────────────┘        { reply, session_id }      └──────────┬───────────┘
                                                                  │
                                                                  ▼
                                                     ┌────────────────────────┐
                                                     │ Hugging Face            │
                                                     │ tokenizer + Qwen2.5     │
                                                     │ 0.5B-Instruct model     │
                                                     │ (PyTorch, in-process)   │
                                                     └────────────────────────┘
```

- The **frontend** is a single-page chat app: an input box, a message list,
  a reset button. It POSTs each user message to the backend and appends the
  reply it gets back.
- The **backend** is a single FastAPI process that loads the model once at
  startup (`on_startup` event) and keeps it resident in memory for fast
  repeated inference (loading a transformer from disk takes seconds; you
  don't want to do that per-request).
- The **model** is a decoder-only transformer (same family of architecture
  as GPT). It is *instruction-tuned*, meaning it was fine-tuned by its
  creators specifically to follow chat-style prompts and hold a
  conversation, rather than just doing raw next-token completion.

## 4. Request flow (what happens when you send one message)

1. User types a message in the React UI and hits **Send**.
2. Frontend calls `POST /chat` with `{ message, session_id }`
   (`session_id` is `null` on the very first message).
3. Backend looks up (or creates) that session's conversation history —
   an in-memory Python list of `{role, content}` turns (`user`/`assistant`),
   like a transcript.
4. The new user message is appended to the history.
5. `tokenizer.apply_chat_template(...)` turns the structured
   conversation history into the exact prompt string/format the model
   was trained to expect (each model family has its own special tokens
   marking turns — the chat template handles this automatically).
6. The tokenizer converts that prompt string into **token IDs** (the
   model doesn't see text, it sees integers indexing into its
   vocabulary).
7. `model.generate(...)` runs the transformer **autoregressively**: it
   predicts a probability distribution over the next token, samples one
   (using `temperature=0.7`, `top_p=0.9` for controlled randomness),
   appends it, and repeats — up to 256 new tokens or until it produces an
   end-of-turn token.
8. The generated token IDs are decoded back into text.
9. The reply is appended to the session history (so the model has memory
   of it next turn) and returned to the frontend as JSON.
10. Frontend renders the bot's bubble in the chat window.

Conversation history is capped (last ~12 turns) before being fed back into
the model, since transformers have a finite **context window** — the older
the message, the more it costs in tokens and the less it matters.

## 5. What "transformer-based" means here (for explaining the internals)

Qwen2.5-0.5B-Instruct is a **decoder-only transformer**, the same class of
architecture as GPT-2/GPT-3/GPT-4, Llama, and Mistral. Key ideas, in case
you're asked to explain them:

- **Tokenization**: text is split into subword tokens (via a
  Byte-Pair-Encoding-style vocabulary), each mapped to an integer ID.
- **Embeddings**: each token ID is looked up in an embedding matrix to get
  a dense vector; positional information is added so the model knows token
  order.
- **Self-attention**: for every token, the model computes attention scores
  against all *previous* tokens (causal/masked attention — it can't look
  ahead) to decide which earlier words are relevant to predicting the
  next one. This is what lets the model use long-range context (e.g.
  remembering something said 3 sentences ago).
- **Multi-head attention**: attention is computed several times in
  parallel with different learned projections, so the model can track
  multiple kinds of relationships (grammar, topic, coreference, etc.)
  simultaneously.
- **Feed-forward layers**: after attention, each position passes through a
  small MLP, applied identically at every position.
- **Stacked layers**: many attention + feed-forward blocks are stacked
  (residual connections + layer norm between them) so the model can build
  up increasingly abstract representations.
- **Output head**: the final layer produces a probability distribution
  over the entire vocabulary for "what token comes next," which is how
  text is generated one token at a time (autoregressive generation).
- **Instruction tuning**: after the base model is pretrained on raw text
  (next-token prediction over a huge corpus), it's further fine-tuned on
  curated conversational/instruction data so it responds helpfully to
  chat-formatted prompts instead of just free-associating text.

## 6. Why these specific choices

- **Qwen2.5-0.5B-Instruct**: small enough (≈500M parameters) to run on a
  normal laptop CPU with acceptable latency, but still instruction-tuned
  and coherent — unlike training a transformer from scratch, which would
  need massive data/compute to produce usable conversation quality.
- **Hugging Face `transformers`**: the standard, well-documented library
  for loading and running pretrained transformer models locally, with a
  consistent API across model families (swapping the model is a one-line
  config change — see `MODEL_NAME` in `backend/main.py`).
- **FastAPI**: minimal, async-friendly Python web framework with automatic
  request/response validation (via Pydantic) and built-in interactive API
  docs at `/docs`.
- **React + Vite**: fast, standard modern frontend stack; Vite gives
  near-instant dev server startup and hot module reload while iterating
  on the UI.
- **In-memory session store**: simplest possible way to keep conversation
  context per user for a local/demo project. (Documented limitation: not
  persistent across server restarts, not suitable for multi-process
  deployment — would swap in Redis/a database for production.)

## 7. Project structure

```
aichatbot/
├── backend/
│   ├── main.py            # FastAPI app: model loading, /chat, /reset, /health
│   ├── requirements.txt   # Python dependencies
│   └── venv/               # isolated Python environment (not committed)
├── frontend/
│   ├── src/
│   │   ├── App.jsx         # Chat UI component (state, fetch calls, rendering)
│   │   ├── App.css         # Chat UI styling
│   │   └── main.jsx        # React entry point
│   ├── package.json
│   └── node_modules/       # JS dependencies (not committed)
├── README.md               # setup/run instructions
└── PROJECT_PLAN.md         # this file
```

## 8. How to run it

```bash
# Backend (terminal 1)
cd backend
venv\Scripts\activate
uvicorn main:app --reload --port 8000

# Frontend (terminal 2)
cd frontend
npm run dev
```

Then open the Vite dev server URL (default `http://localhost:5173`).

## 9. Likely follow-up questions and short answers

- **"Did you train the model yourself?"** No — training a transformer from
  scratch needs enormous data and compute. I used a pretrained,
  instruction-tuned open-source model (Qwen2.5-0.5B-Instruct) from Hugging
  Face and built the application layer (API + UI + conversation
  management) around it.
- **"How does it remember context?"** The backend stores each session's
  message history server-side and re-sends the whole (trimmed) transcript
  to the model on every turn — the model itself is stateless per call.
- **"Could you swap in a bigger/different model?"** Yes — change the
  `MODEL_NAME` environment variable to any compatible Hugging Face causal
  LM (e.g. `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, a Llama or Mistral
  variant); no other code changes needed as long as it supports
  `apply_chat_template`.
- **"Why not call an API like OpenAI/Claude instead?"** This setup runs
  fully locally/offline with no API key or per-token cost, which suits a
  learning project — trade-off is lower answer quality than a large
  hosted model.
- **"What's the difference between this and ChatGPT?"** Same underlying
  architecture family (decoder-only transformer with self-attention) and
  same core mechanism (autoregressive next-token generation), just at a
  vastly smaller parameter scale and trained on far less data/compute.
