# Agentic Research Engine

A web research tool that links each finding to the exact excerpt it cites. Open a claim in the report to read its evidence, follow the original source, and see how the draft was reviewed.

## Try the source walkthrough

Use Python 3.12. From the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, use `python3.12 -m venv .venv` and replace the Windows interpreter path with `.venv/bin/python`.

Open [localhost:8501](http://localhost:8501) and select a question. The walkthrough includes English and Persian reference answers based on nine official Python Enhancement Proposals. Switch to **Recorded model run** to see what the evaluated local model returned for the same question. Expand a finding to inspect its evidence or download the Markdown report. Both views run without provider credentials or network access after installation.

## Live research

Switch to **Live research** and enter OpenAI and Tavily keys in the sidebar or copy `.env.example` to `.env` and configure credentials there. Environment credentials remain on the server. To inspect search results without model calls, turn off **Synthesize and review findings**.

A local OpenAI-compatible model can replace the hosted model. Use a server that supports JSON-schema response formatting. For example, serve a GGUF with llama.cpp:

```shell
llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 8080 --ctx-size 4096 --alias local-research --reasoning-format none
```

Set `LOCAL_LLM_URL=http://127.0.0.1:8080/v1` and `LLM_MODEL=local-research`. Live web search still requires Tavily. The evaluation runner below uses the same model path with saved official excerpts and requires no Tavily key.

| Setting | Default | Purpose |
| --- | --- | --- |
| `LLM_MODEL` | `gpt-4o-mini` | Hosted model name or configured local alias |
| `LLM_TEMPERATURE` | `0.1` | Model sampling temperature |
| `MAX_RESEARCH_QUERIES` | `4` | Planned queries, up to 5. Set 1 to skip model planning |
| `MAX_SEARCH_RESULTS` | `5` | Results per query, up to 10 |
| `MAX_REVISION_LOOPS` | `1` | Writer revisions, up to 3 |
| `MAX_OUTPUT_TOKENS` | `600` | Provider output limit per model call |
| `REQUEST_TIMEOUT` | `45` | Provider request timeout in seconds, up to 120 |
| `ENABLE_SEARCH`, `ENABLE_LLM` | `true` | Default settings for live mode |

## How a report is built

```text
Question → Search → Deduplicated evidence → Draft claims → Citation checks → Model review
                                              ↑                          │
                                              └── bounded revision ──────┘
```

Search results are normalized and capped before any drafting call. Sources get stable IDs derived from their normalized URLs. The writer returns structured claims and quotes, and the application checks that each cited ID exists and each quote matches the retrieved excerpt after whitespace normalization. If that check fails, a revision can repair the draft and the UI withholds the invalid findings.

The reviewer checks relevance and support using the supplied excerpts. A rejected draft can trigger another writer pass within the configured budget. Malformed review responses or provider failures produce **review unavailable**. Missing evidence produces **insufficient evidence**. The report and the UI record these states, and the run details show individual model-call timing and provider-reported token usage when available.

Excerpt matching checks traceability. The reviewer's approval is a model judgment and still needs human review for consequential use. Tavily results provide excerpts with links. Full source verification remains a manual step.

## Reproduce the evaluation

```shell
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m scripts.verify_sources
python -m scripts.evaluate --model local-research --output reports/local-results.json
```

Source verification contacts the official Python PEP site. The evaluation runs 20 questions against a fixed set of excerpts so the first draft and the final draft see the same evidence. See [the evaluation notes](reports/EVALUATION.md) for the exact run, results, and limitations.

## Run with Docker

```shell
docker build -t agentic-research-engine .
docker run --rm -p 127.0.0.1:8501:8501 agentic-research-engine
```

For hosted live providers, add `--env-file .env` before the image name. The container runs as a non-root user. For a public walkthrough, serve it without shared provider credentials. Live queries go to Tavily and the question and retrieved excerpts go to the configured model. Use trusted provider credentials and keep sensitive material out of live queries.

The project code is available under the [MIT License](LICENSE). The [data notes](data/README.md) identify the origin and terms of the bundled excerpts.
