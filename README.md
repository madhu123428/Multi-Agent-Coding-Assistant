# Multi-Agent Coding Assistant (Hybrid Local + Free API)

A zero-cost coding assistant designed for a **16GB Apple Silicon Mac**:
- **Free Cloud APIs (Groq / Gemini)**: Planner and Coder agents where tool-calling reliability matters most.
- **Local Ollama**: Embeddings (`nomic-embed-text`), confidential PDF workflows, and lightweight Reviewer/Summarizer tasks.

## Phase 1: Single Agent + Tool Loop

### Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set at least one provider (in `.env` or your shell):
- **Groq (free tier)**: `export GROQ_API_KEY="your_key"`
- **Gemini (free tier)**: `export GEMINI_API_KEY="your_key"`
- **Local Ollama**: install from `ollama.com`, then `ollama pull llama3.1:8b`

### Run
```bash
# Interactive mode (defaults to LLM_PROVIDER in .env or groq)
python agent.py

# Single-shot comparison between providers
python agent.py --provider groq --task "Create hello.py that prints the first 10 fibonacci numbers, then read it back to verify."
python agent.py --provider ollama --task "Create hello.py that prints the first 10 fibonacci numbers, then read it back to verify."
```

### Offline Tests
```bash
python3 -m unittest discover -s tests -v
```

## Phase 2: Docker Sandbox & Evaluation

### 1. Start a lightweight container runtime (16GB Mac)
Use **Colima** (lightest on RAM) or **OrbStack** instead of heavy defaults:
```bash
brew install colima docker
colima start --cpu 2 --memory 2
docker build -t coding-assistant-sandbox:latest sandbox/
```

### 2. Run the agent with sandboxed `run_command`
```bash
# Prompts for approval before every run_command call (auto-enabled when Docker is installed)
python agent.py --provider groq --sandbox --task "Write calc.py and test_calc.py, then run pytest -v to verify."

# Skip approval prompts when running trusted local tasks
python agent.py --provider groq --sandbox --auto-approve --task "Write calc.py and test_calc.py, then run pytest -v."
```

### 3. Run the Phase 2 evaluation benchmark
```bash
python -m eval.run_eval --provider groq
python -m eval.run_eval --provider gemini
python -m eval.run_eval --provider ollama
```

## Phase 3: Standalone PDF RAG (Local-Only)

All PDF parsing, chunking, embeddings (`nomic-embed-text`), and optional Q&A (`llama3.1:8b`) run locally so confidential company documents never leave your machine.

### 1. Create sample PDFs, ingest, and run the 20-question RAG evaluation
```bash
python -m eval.eval_rag --setup
```

### 2. Ingest your own PDFs in `data/pdfs/`
```bash
python -m rag.ingest --reset
```

### 3. Search or ask questions with citations
```bash
# Retrieve top chunks with [filename p.N] citations
python -m rag.retriever "What is the API rate limit?"

# Synthesize a cited answer using local Ollama only
python -m rag.retriever "What is the API rate limit?" --ask
```

## Phase 4: MCP Integration (Workspace + RAG Servers)

Tools are exposed over stdio using the official MCP SDK (`mcp>=2.0.0` `MCPServer`) and discovered dynamically by `MCPClientManager`:
- `mcp_servers/workspace_server.py`: `list_files`, `read_file`, `write_file`, and optional Docker `run_command` (`--sandbox`)
- `mcp_servers/rag_server.py`: `search_company_docs` and `list_company_docs`

```bash
# Run the agent using dynamically discovered MCP tools (use --provider ollama for confidential PDFs)
python agent.py --provider ollama --mcp --no-sandbox --task "Check the rate limit in company docs and write rate_limit_note.txt"

# Or test with Groq + Docker sandbox on non-confidential sample PDFs
python agent.py --provider groq --mcp --sandbox --auto-approve --task "Check coding standards for testing, write a module + pytest, and run pytest -v."
```

## Phase 5: Multi-Agent Orchestrator (LangGraph)

`app.py` runs a bounded **Planner → Docs/RAG → Coder → Reviewer** graph over MCP with per-role model selection:
- **Planner** (`groq` default) → Pydantic `ExecutionPlan`
- **Docs/RAG** (`ollama` default) → local-only queries over `company-rag` MCP
- **Coder** (`gemini` default) → file/Docker MCP tools
- **Reviewer** (`ollama` default) → Pydantic `ReviewVerdict`, looping back to Coder up to `--max-retries`

```bash
python app.py --workspace-dir /path/to/your/project --sandbox --auto-approve --task "Write rate_limiter.py following our API rate limit policy and add pytest tests."
```

## Browser Mini-IDE & Web UI (FastAPI + Live SSE)

Start the local 3-pane Mini-IDE to explore any project folder, edit & save files (`Cmd/Ctrl+S`), inspect `git diff`, run commands inside Docker, stream multi-agent tasks with interactive command approvals, and manage local PDFs:

```bash
python -m ui.server --port 8008
# Open http://127.0.0.1:8008 in your browser
```
