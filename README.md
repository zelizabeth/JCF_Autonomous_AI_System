# JCF Autonomous Agent — AAI3004 Course Project

Multi-agent conversational assistant for the Jamaica Constabulary Force (JCF): two RAG pipelines (baseline vs Docling),
a supervisor agent with two specialist subagents, human-in-the-loop approval for high-risk actions, prebuilt
LangChain middleware, and a Streamlit dashboard.

## How this repo is built

This starter holds only the data, configuration and document templates. Each team member creates the code
files for their own labs

## Streamlit App
https://zelizabeth-jcf-autonomous-ai-system-app-q9f38z.streamlit.app/

## Quick start (run in this order, once the code files exist)

```bash

uv venv
uv sync

#create your .env then add your GROQ_API_KEY

python -m build_tables            # 1. clean CSV tables 
uv run python ingest_baseline.py
uv run python ingest_docling.py
python -m benchmark               # 4. retrieval benchmark  
uv run streamlit run app.py
```

## Layout

| Path | Purpose |
|---|---|
| `data/raw/` | the 5 official JCF PDFs (file names are a naming convention — see `config.py`) |
| `config.py` | all paths, model names, collection names |
| `build_tables.py` | PDF tables → validated CSVs for exact lookups |
| `ingest_baseline.py` / `ingest_docling.py` | Phase 1 pipelines |
| `retrievers.py`, `benchmark.py` | shared retrieval + benchmark |
| `tools.py` | all agent tools (read-only + HITL-gated actions) |
| `subagents.py` | Traffic Fine Specialist + Crime Statistics Analyst |
| `middleware.py` | middleware stacks, HITL policy, telemetry |
| `agent.py` | supervisor `create_agent` + `MemorySaver` |
| `app.py` | Streamlit UI |
| `docs/` | contribution matrix, AI log |

Actions (`issue_traffic_notice`, `notify_email`, `log_sighting_report`) are simulated: they append to
`results/actions_log.jsonl` and never send real emails or notices.
