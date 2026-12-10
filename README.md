# Multi-Stage LLM Workflow for Project Planning

Turns a vague course-project brief into a concrete project plan that cites retrieved sources.
Course project for *Artificial Intelligence* at Zhejiang University (June 2026, team of 2, lead developer).

## Pipeline

```
brief ─► 1. Requirement analysis ─► 2. Topic generation ─► 3. Search planning
                                                              │
         5. Plan synthesis ◄─ 4. Critique ◄─ retrieval (Bing + OpenAlex + page text)
```

| Stage | Role | Temperature |
|---|---|---|
| Requirement analysis | extract deliverables, constraints, grading points | 0.4 |
| Topic generation | propose candidate topics with feasibility notes | 0.7 |
| Search planning | emit a JSON query plan (key techniques + queries) | 0.2 |
| Critique | review feasibility and demo risk | 0.3 |
| Plan synthesis | final plan grounded in retrieved material | 0.4 |

## Highlights

- **Retrieval**: LLM-generated JSON query plans are cleaned by rules, sent to Bing, and re-ranked by keyword weighting with a low-quality-domain blocklist. When fewer than 3 useful results come back, it falls back to the **OpenAlex** scholarly API. Page text is fetched as grounding context.
- **Stateless requests**: earlier topics used to leak into unrelated requests through conversation memory, so each request is now an independent call plus live retrieval.
- **Resilient LLM client**: exponential backoff, `Retry-After` handling for HTTP 429, truncation detection and per-stage token budgets, so it runs on free-tier APIs.
- **Web app**: a standard-library `ThreadingHTTPServer` with 3 REST endpoints (`/api/analyze`, `/api/research`, `/api/generate`), path-traversal protection, and a plain HTML/CSS/JS front end that shows each stage's output as a card.

## Run

```bash
pip install -r requirements.txt
cp agents.env.example agents.env   # then add your API key
python web_app.py                  # open http://127.0.0.1:8000
```

Command-line mode: `python agents.py`.

## Files

| Path | Contents |
|---|---|
| `agents.py` | the five agents, retrieval, LLM client |
| `web_app.py` | HTTP server and REST endpoints |
| `web/` | front end |
| `docs/report_zh.pdf` | course report (Chinese) |
