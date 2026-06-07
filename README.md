# Student Assistant Agent

An AI student assistant built on **LangGraph** + **GPT-4o**. It answers questions
about your coursework by calling the **Canvas LMS** API.

This is a 7-day build. **Day 1** is a terminal-only ReAct agent with one real
Canvas tool that can answer *"What assignments do I have due this week?"*

## Stack

- Python 3.10+
- LangGraph (agent orchestration) + LangChain Core
- OpenAI GPT-4o (reasoning)
- Canvas REST API (tool)
- FastAPI + Supabase — added later in the plan

## Project layout

```
student-agent/
├── agent/
│   ├── state.py     # AgentState (TypedDict) — the shared graph state
│   └── graph.py     # the compiled ReAct graph (exported as `graph`)
├── tools/
│   └── canvas.py    # get_upcoming_assignments() — Canvas API tool
├── api/             # FastAPI server (later)
├── db/              # Supabase persistence (later)
├── main.py          # terminal chat loop
├── requirements.txt
├── pyproject.toml
└── .env.example
```

## Setup (from scratch)

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create your .env from the template
cp .env.example .env

# 4. Edit .env and fill in your keys (see below)
```

### Environment variables

| Key                | Needed when | Notes                                                        |
| ------------------ | ----------- | ------------------------------------------------------------ |
| `OPENAI_API_KEY`   | Day 1       | Required to run the agent at all.                            |
| `CANVAS_API_TOKEN` | Day 1       | Canvas → Account → Settings → "+ New Access Token".          |
| `CANVAS_BASE_URL`  | Day 1       | e.g. `https://canvas.instructure.com` (no trailing slash).   |
| `SUPABASE_URL`     | later       | Leave blank for now.                                         |
| `SUPABASE_KEY`     | later       | Leave blank for now.                                         |

## Run

```bash
python main.py
```

Then chat in the terminal:

```
You: What assignments do I have due this week?
```

Type `exit` to quit.

## How it works

`main.py` loads `.env`, then feeds your input into the compiled LangGraph graph.
The graph runs a **ReAct loop**:

```
reasoning ──(model requests a tool?)──> tools ──> reasoning ──(done)──> END
```

- **reasoning** — GPT-4o sees the conversation and either answers directly or
  emits a tool call.
- **tools** — executes the requested tool (e.g. `get_upcoming_assignments`) and
  feeds the result back.

See the comment at the top of `agent/graph.py` for why the graph is built
manually instead of with `create_react_agent`.

## Memory architecture

The assistant has two distinct memory systems that work together: one for
remembering things within a single conversation, and one for remembering things
permanently across all future conversations.

---

### 1. Conversation memory (in-session)

**What it is:** Everything said in the current Telegram chat — your messages and
the assistant's replies — is kept in a running list called `history`. This is
what lets the assistant follow along as a conversation develops ("you just told
me your exam is on Friday, so…").

**How long it lasts:** Only for the current session. If the bot restarts, or you
send `/start`, the history is wiped and the assistant starts fresh with no memory
of what you said before.

**Where it lives in the code:**
- `bot/telegram_bot.py` — the `history` list inside `_run_agent_streaming()` is
  stored in `context.chat_data["history"]`, which python-telegram-bot keeps alive
  for as long as the bot process is running.
- Each time you send a message, your new message is appended to `history`, the
  whole list is passed to the agent graph, and the updated list (now including the
  assistant's reply) is saved back.

---

### 2. Persistent memory (cross-session)

**What it is:** Facts the assistant has explicitly been told to remember — your
goals, deadlines, preferences — saved to a cloud database (Supabase) so they
survive restarts and are available in every future conversation.

**How long it lasts:** Permanently, until overwritten or deleted.

**How it works — two stores under the hood:**

| Store | Table in Supabase | What goes in it | How it's retrieved |
|---|---|---|---|
| **Fact store** | `user_facts` | Structured key/value pairs, e.g. `grade_goal = "Distinction"` | Exact lookup by key |
| **Semantic store** | `conversation_memory` | The same fact phrased as a natural sentence, converted into a mathematical "fingerprint" (an embedding) | Similarity search — finds memories that *mean* something close to your question, even if the wording differs |

The reason both stores exist: the fact store is reliable for exact lookups, while
the semantic store lets the assistant surface relevant context it wasn't
explicitly asked for (e.g. recalling your stress about finals when you ask for
study advice).

**Where it lives in the code:**

- `memory/supabase.py` — the database layer. Four functions:
  - `save_fact(key, value)` — writes a key/value pair to `user_facts`, overwriting
    any previous value for that key.
  - `get_fact(key)` — reads a single fact by its exact key.
  - `save_memory(content)` — converts a sentence into a 1536-number embedding
    (using OpenAI's `text-embedding-3-small` model) and stores it in
    `conversation_memory`.
  - `recall_memories(query, n)` — converts `query` into an embedding and returns
    the `n` most similar stored memories, ranked by closeness.

- `tools/memory.py` — wraps the above into two agent tools the LLM can call:
  - `remember_fact(key, value)` — called when you tell the assistant something
    worth keeping. It saves to **both** stores: the fact store for exact recall and
    the semantic store so the fact can surface in future similarity searches.
  - `recall_context(query)` — called before the assistant answers anything that
    might depend on past context. It runs a semantic search and hands the top
    matches back to the model.

---

### How the two systems interact

```
You send a message
        │
        ▼
   In-session history ──────────────────────────────────────────────┐
   (everything said this session)                                    │
        │                                                            │
        ▼                                                            │
   recall_context() searches persistent memory                       │
   (finds relevant facts from past sessions)                         │
        │                                                            │
        ▼                                                            ▼
   GPT-4o reasons over both ──────────────────────────> Reply sent to you
        │
        │  (if you said something worth remembering)
        ▼
   remember_fact() saves to Supabase
   (available in all future sessions)
```

In short: the in-session history gives the assistant short-term awareness of your
current conversation, while Supabase gives it long-term awareness of who you are.

---

## Smoke test before adding Canvas credentials

You only need `OPENAI_API_KEY` to confirm the agent loop works. See the testing
commands the assistant provided, or run `python main.py` and ask a non-Canvas
question like *"Hi, what can you help me with?"* — the agent should reply without
calling any tool.
