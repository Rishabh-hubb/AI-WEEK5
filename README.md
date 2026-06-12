# Insurance Policy Assistant (Agentic RAG)

An AI agent that answers questions about insurance policy documents and calculates premiums — deciding on its own which tools to use, in what order, and combining the results into a single grounded answer. Built with Google's Gemini API, and implemented two ways: from scratch and with LangGraph.

The agent runs in a web UI, shows its reasoning steps, searches real policy documents via RAG, and — crucially for a regulated domain like insurance — refuses to answer when the information isn't in the documents instead of inventing it.

## What it does

Ask a question in plain language and the agent figures out how to answer it:

- *"Who is a Minor?"* → searches the documents, answers from the policy's own text (a person under 18)
- *"Premium for a 35-year-old with 10 lakh cover for 20 years?"* → calculates it with a tool
- *"Premium for a 30-year-old with 5 lakh cover for 15 years, and what is the free look period?"* → does **both**: calculates the premium AND searches the policy, then combines them
- *"What is the claim settlement ratio?"* → searches, finds nothing, and honestly says it couldn't find it

The web UI shows not just the answer but *how the agent got there* — which tools it called, in what order.

## How it works

The agent is a reasoning loop with two tools:

1. **`search_policy`** — a RAG pipeline over the policy documents
2. **`calculate_premium`** — a function that computes premiums

On each step the model decides whether to call a tool or give a final answer. After a tool runs, its result is fed back and the loop continues — so the agent can chain multiple tool calls before answering. A system instruction keeps it grounded: search before answering policy questions, base answers on tool results, refuse when the answer isn't found.

### Implemented two ways
- **From scratch** — the loop, tool dispatch, and message handling written by hand, to understand the internals.
- **With LangGraph** (`create_agent`) — the production approach: one call, with streaming and structured message tracing built in.

Building it by hand first means the framework isn't a black box — every part is understood, which makes it debuggable. (Also explored Microsoft Semantic Kernel as the .NET equivalent of these patterns.)

### The RAG pipeline behind `search_policy`

1. **Load & chunk** — documents split by definition (each numbered clause becomes one chunk), which gives far better retrieval than fixed-size character chunks
2. **Embed** — chunks embedded with `gemini-embedding-001` using `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types
3. **Store** — embeddings saved in a persistent Chroma vector database (embedded once, reused), with metadata tagging each chunk's source document
4. **Retrieve** — most relevant chunks found by similarity search, optionally filtered to a specific document
5. **Generate** — the agent reasons over the retrieved chunks to answer

Handles **multiple documents** with source attribution and per-document filtering.

## Why chunking matters (a key lesson)

Early on, retrieval pulled wrong chunks because documents were split by character count, slicing definitions in half. Switching to definition-based chunking fixed retrieval almost entirely, with no other change. The takeaway: **retrieval quality is mostly chunking quality.**

## Evaluation

Includes an evaluation harness (`evaluate.py`) that measures the system against a test set of known answers — checking **retrieval accuracy** and **answer accuracy** separately, so a failure can be diagnosed as either a retrieval or a generation problem. It also verifies the system correctly refuses questions whose answers aren't in the documents.

## Tech stack

- **Python**
- **Google Gemini API** (`google-genai`) — embeddings, generation, function calling
- **LangChain / LangGraph** — agent framework (`create_agent`)
- **ChromaDB** — persistent vector storage and similarity search
- **Streamlit** — web UI

## Setup

```bash
# clone and enter
git clone <your-repo-url>
cd <repo>

# virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# dependencies
pip install -r requirements.txt

# API key — create a .env file with:
# GEMINI_API_KEY=your-key-here
# (key from https://aistudio.google.com)
```

## Usage

**Web app (recommended):**
```bash
streamlit run app.py
```
Ask a question, see the answer plus the agent's reasoning steps.

**Command line:**
```bash
python agent_langgraph.py    # run the LangGraph agent
python evaluate.py           # run the evaluation harness
```

## Project structure

| File | Purpose |
|------|---------|
| `agent_langgraph.py` | The agent (LangGraph `create_agent`) + UI helper |
| `app.py` | Streamlit web UI showing the agent's steps |
| `retrieve.py` | Embeddings + persistent Chroma store + retrieval (multi-document, filterable) |
| `rag.py` | Plain RAG question-answering |
| `chunk.py` | Definition-based document chunking |
| `embed_intro.py` | Gemini client + embedding setup |
| `evaluate.py` | Evaluation harness (retrieval + answer accuracy) |
| `policy_a.txt`, `policy_b.txt` | Sample insurance policy documents |

## Notes

- API keys load from `.env` (gitignored — never committed).
- The Chroma store persists in a local `chroma_db/` folder (gitignored).
- Sample documents are publicly available LIC sample policies, used for demonstration.

## What I learned building this

- **Tool calling** — how an LLM invokes functions, extracting arguments from natural language
- **RAG** — answering from a document set rather than training data; embeddings, chunking, persistence, metadata, source attribution
- **Agentic reasoning** — choosing among tools, chaining them across steps, deciding when a task is complete
- **Grounding & honesty** — that a confident answer isn't necessarily a grounded one; forcing answers from retrieved text and refusing when information is absent
- **Evaluation** — measuring retrieval and answer quality separately to diagnose where a failure happens
- **Frameworks** — building the agent by hand *and* with LangGraph, and understanding the build-vs-framework tradeoff

Built from scratch first, then with a framework — so every part of the pipeline is understood, not just wired together.
