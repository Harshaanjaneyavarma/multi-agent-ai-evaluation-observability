# Version 3.3 • Candidate source checks

Run bash start.sh, then Experiments → Local Ollama → 20 packets. Keep Check candidate sources enabled for the hybrid comparison. The API requires hybrid=true explicitly. The baseline stays raw. In Case inspector expand Execution trace for raw_facts and adjustments. To replay an Ollama export (hybrid runs use raw_facts) use .venv/bin/python replay.py PATH_TO_JSON. Rules were tuned on these synthetic examples. Use new independent cases for generalization.

# Evidence lab · Version 3

Start with **demo.html** in your browser. Click P16 and toggle **Keep duplicate source IDs**. You are switching between two recorded, deterministic fixture runs. No installation is needed to view them.

For live experiments, run **bash start.sh** in this directory, then choose **Experiments** in the sidebar. The original article pipeline is still available on the home page. The two workflows share local SQLite storage and have separate scorecards.

Read [LAB.md](LAB.md) for a worked example, scoring definitions, source map, CLI and API exercises. Use only synthetic data. No real payer integration or clinical decision is implemented.

# Multi-agent evaluation and observability

Ask a question, inspect the generated article and compare model calls across runs. The default path uses your existing local Ollama model. No OpenAI key is needed.

## Start on a Mac

1. Extract the ZIP into a new folder. Open **multi-agent-evaluation-v3.3** in VS Code. Keep your old project.
2. Open Ollama. In **Terminal → New Terminal** check that `ollama list` includes `llama3.2:1b`. If missing, run `ollama pull llama3.2:1b`.
3. Run `bash start.sh`. The first run needs internet for Python dependencies. It creates a private .venv in this new folder. Python 3.12 is recommended. To choose it when installed, run `PYTHON=python3.12 bash start.sh` before the first launch.
4. Visit http://127.0.0.1:8501 if the browser does not open. Choose a test case or enter a question and click **Run three agents**. Expand the article, inspect the trace and compare the token trend after another run. Use Control+C in the terminal to stop.
5. For your previous history, before first launch copy the old traces.db into this folder beside main.py with the old app stopped. Keep a backup. Do not overwrite a new database. The original schema is unchanged. Leave .env and venv behind.

## Other commands

After setup, run these from the same folder in a new terminal.

| Command | Purpose |
| --- | --- |
| `bash start.sh test` | Offline model fixtures, temporary database and Streamlit tests |
| `bash start.sh api` | Start Swagger at http://127.0.0.1:8000/docs |
| `.venv/bin/python main.py "How does RAG work?"` | Generate one article and print results |
| `.venv/bin/python main.py --batch` | Run all four questions in datasets/test_cases.json |
| `.venv/bin/python -m pip install -r optional.txt` | Add DeepEval and Langfuse |
| `.venv/bin/python main.py --deep` | Batch with a custom offline DeepEval metric |

Try POST /runs in Swagger with `{"topic":"How does RAG work?"}`. It returns the article and research for that request. GET /runs?limit=20&offset=0 lists saved summaries. GET /runs/{trace_id} retrieves one. GET /health checks SQLite. A workflow failure returns 502 and a trace ID. A model quality verdict of NEEDS REVIEW can still accompany a successful HTTP 201.

## Implementation

The CLI, API and dashboard call service.run. LangGraph passes topic → research → article → review. The three roles share a model. Research uses model knowledge without browsing. Pydantic validates five integers and feedback. The graph retries malformed review output once. The evaluator uses validated fields directly.

The quality score is the mean of relevance, clarity, completeness, 10 minus factual errors, and 10 minus unsupported claims. PASS needs at least 7 overall and both risk scores at most 3. These thresholds are starting choices. A confident reviewer can repeat the writer's mistakes. For a manual check, look for claims that agentic AI requires self-awareness and compare with a trusted reference.

Dataset coverage is the fraction of listed substrings found in the article, ignoring case. Review the short reference manually. DeepEval wraps this same metric with a 0.75 threshold, separate from the model verdict. Substrings can match irrelevant words or miss synonyms. Neither score establishes factual truth.

LangChain callbacks measure individual model calls, including retries. A successful call may still return malformed content. Run time includes orchestration and evaluation, excluding database persistence. Missing token counts remain unknown. SQLite stores UTC time, question, model, review feedback, scores, per-call metrics and error type. Full research and articles are only returned in the current session. The dashboard filters the newest 500 records and exports those matching as JSON.

## Optional integrations

- Langfuse is off by default. After installing optional.txt, configure LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL in your shell for a trusted instance and set ENABLE_LANGFUSE=1 before launching. The LangChain handler can transmit full prompts and outputs. Find local_id in metadata to correlate runs. Check ingestion in Langfuse separately. Unset ENABLE_LANGFUSE to stop exporting.
- Docker Desktop on Mac with Ollama on the host can use `docker compose up --build`. Open the same two URLs. The containers share a dedicated history volume. Stop with `docker compose down`. The image includes core dependencies only. If host Ollama is unreachable, use the native launcher. Do not expose Ollama publicly.
- LOCAL_MODEL selects another installed local model. OLLAMA_BASE_URL selects the server. TRACE_DB selects a SQLite file in an existing writable directory. The project does not load .env automatically.

## Troubleshooting and privacy

Use synthetic prompts only. Local history and exports contain questions and reviewer text. Keep both web services on localhost, as they lack authentication. Never commit database files, exports or credentials. If a key was shared, revoke it at its provider.

For ConnectionError check that Ollama is running. For ResponseError check the model name with `ollama list`. For ValidationError inspect the question or try a larger installed model. For a busy port stop the previous instance. For a fresh dependency install use a new extraction. If an old terminal still displays a previous virtual environment, the launcher uses the new folder's .venv explicitly.

See INTERVIEW.md for a short demo plan.
