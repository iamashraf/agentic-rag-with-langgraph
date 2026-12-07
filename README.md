# agentic-rag-with-langgraph

A command-line research agent that writes a cited competitor report for a company. One agent per company uses tool calling to choose what to search, grades what it found, and searches again if needed.

It is a small demo of the engineering around a language model: limits on tools, recovery from failures, and checks on what the model writes.

Python 3.12+ · LangGraph · Chroma · Tavily · OpenAI or Ollama · Apache 2.0

## What this demonstrates

| Skill | How | Code | Tests |
|---|---|---|---|
| Agent orchestration | Parallel research agents fan out and merge in a LangGraph graph, with a concurrency limit | [graph.py](src/agentic_rag/graph.py) | [test_graph.py](tests/test_graph.py) |
| Tool design | Typed schemas, strict validation, call caps, errors the model can recover from | [research.py](src/agentic_rag/agent/research.py) | [test_research.py](tests/test_research.py) |
| Retrieval | Company metadata filter, then a model grades whether the evidence is enough | [retrieve.py](src/agentic_rag/kb/retrieve.py), [grade.py](src/agentic_rag/agent/grade.py) | [test_kb.py](tests/test_kb.py) |
| Fault tolerance | Retries with jitter, `Retry-After`, deadline, circuit breaker, partial results | [web_search.py](src/agentic_rag/tools/web_search.py) | [test_web_search.py](tests/test_web_search.py) |
| LLM security | Claims need a quote from their source. Code writes the report structure | [claims.py](src/agentic_rag/nodes/claims.py), [report.py](src/agentic_rag/nodes/report.py) | [test_injection.py](tests/test_injection.py) |
| Known gaps | Three attacks that still work are written as tests marked "expected to fail" | [injection.md](docs/injection.md) | [test_injection_open.py](tests/test_injection_open.py) |

Tests use fake models and searches. They need no keys and no network.

## How it works

```mermaid
flowchart LR
  input[company name] --> profile
  profile -->|not a real company| reject
  profile -->|one agent per company| research
  profile -.-> web[web search]
  profile -.-> kb[(knowledge base)]
  research <--> kb
  research <--> web
  research --> report
```

| Step | What happens | Code |
|---|---|---|
| Profile | Confirms the company and names its sector and competitors | `nodes/company.py` |
| Research | Searches and grades, in parallel for each company | `agent/` |
| Report | Keeps only claims backed by a quote, then cites them | `nodes/report.py`, `nodes/claims.py` |

### The two tools

| Tool | Model supplies | Use it for | Not for |
|---|---|---|---|
| `search_kb` | `query`, 1 to 200 characters | Your analyst documents, tried first | Recent news |
| `search_web` | `topic`, one of a fixed list | What the documents lack | What `search_kb` already answered |

Unknown tools, extra fields and bad values are rejected, and the model is told why. Both tools only read, so a retry changes nothing.

## Design decisions

| Decision | Why | Cost |
|---|---|---|
| The model picks a search topic and code writes the query | Document text does not go into web queries | Less precise searches |
| The model returns claims as JSON and code writes the report | A web page cannot forge headings, links or source lists | A rigid report format |
| A claim without a matching quote is dropped | Citations point at text that exists | Some true statements are lost |
| A competitor needs two websites or your documents | One page cannot plant a rival | Niche competitors can be missed |
| The knowledge base is searched first, by code | Your documents are never skipped | One tool call is always spent on it |

## Quick start

You need [uv](https://docs.astral.sh/uv/), a [Tavily](https://tavily.com) key for web search, and either an OpenAI key or [Ollama](https://ollama.com).

```bash
git clone https://github.com/iamashraf/agentic-rag-with-langgraph.git
cd agentic-rag-with-langgraph
uv sync
cp .env.example .env     # add your keys
uv run agentic-rag ask Amazon
```

Progress goes to stderr and the report to stdout:

```text
[profile] real=True sector='E-commerce & Technology' competitors=['Walmart', 'Alibaba', 'eBay']
[research] Walmart: sources=['web'] sufficient=True errors=[]
[research] Amazon: sources=['internal_kb', 'web'] sufficient=True errors=[]
```

### Run on local models

```bash
ollama pull gpt-oss:20b
ollama pull nomic-embed-text
```

Put this in `.env`:

```bash
OPENAI_API_KEY=ollama
OPENAI_BASE_URL=http://localhost:11434/v1
CHAT_MODEL=gpt-oss:20b
EMBEDDING_MODEL=nomic-embed-text
MAX_PARALLEL_RESEARCH=1
TAVILY_API_KEY=your-key
```

`gpt-oss:20b` uses about 12 GB of memory. The chat model must support tool calling.

## Your own documents

Add `.md` or `.pdf` files to `corpus/`. `ask` loads changes by itself, or load them directly:

```bash
uv run agentic-rag ingest
```

A Markdown file can name its company so searches find it:

```markdown
---
title: Netflix Competitive Brief
company: Netflix
published: 2026-01-15
---
## Strategy
```

The included documents are **synthetic**. They mention real companies, but every figure is made up.

## Settings

| Variable | Default |
|---|---|
| `OPENAI_API_KEY`, `TAVILY_API_KEY` | required |
| `OPENAI_BASE_URL` | OpenAI |
| `CHAT_MODEL` | `gpt-4o-mini` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` |
| `CORPUS_DIR`, `CHROMA_DIR` | `corpus`, `data/chroma` |
| `MAX_TOOL_CALLS` | `5` per company |
| `MODEL_TIMEOUT_SECONDS` | `120` |
| `MAX_PARALLEL_RESEARCH` | `4` companies at once. Use `1` with Ollama |

Settings are read from `.env`, then `.env.local`. Delete `data/chroma` after changing the embedding model.

## Learn from the code

- [docs/concepts.md](docs/concepts.md): the ideas behind the design.
- [docs/learn/](docs/learn/README.md): short lessons with quizzes. Open the HTML files in a browser after cloning.

## Limitations

- Claims are checked against a quote by words, not by meaning. A reversed claim can pass.
- A hostile web page can still skew the report, and can influence the sector and competitor words in web queries. See [docs/injection.md](docs/injection.md).
- With `MAX_TOOL_CALLS=1`, or after a model call fails, the web may not be tried.
- Company aliases are merged only for a small built-in list.
- A document without `company:` is found only in passages that name the company.
- Run one command at a time. The embedded vector store is not safe across processes.
- `chromadb` 1.5.9 has published advisories with no fixed release. They concern the Chroma server. This app uses the embedded store and starts no server.

## Contributing

Issues and pull requests are welcome. Run the tests before you open one:

```bash
uv run pytest
uv run ruff check
```

## License

Apache 2.0. See [LICENSE](LICENSE).
