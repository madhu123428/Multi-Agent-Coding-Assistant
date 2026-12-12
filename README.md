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

### Offline Tool Tests
```bash
python3 -m unittest discover -s tests -v
```
