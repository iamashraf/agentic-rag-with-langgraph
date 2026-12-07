# Concepts

The ideas behind this agentic RAG app, each with the problem it solves and where to read the code.

## Agentic RAG

Plain RAG always does the same thing: retrieve, then answer. Agentic RAG adds decisions. The system judges what it retrieved and chooses what to do next.

Code: `agent/research.py`

## Tool calling

A tool is a function the model can ask the app to run. The model never runs anything itself:

1. The app sends the model each tool's name, docstring and argument schema.
2. The model replies with a tool name and arguments.
3. Code validates them, runs the function and sends the result back.
4. The model reads it and calls again or stops.

Every call needs a reply, including rejected and skipped ones, or the API refuses the next request.

Code: `agent/research.py`

## Designing safe tools

Treat the model's arguments as untrusted input.

| Rule | In this app |
|---|---|
| Say when not to call | Both docstrings do |
| Check tool support | A test call at startup |
| Validate strictly | `extra="forbid"`, length limit, fixed topic list |
| Type the failures | `ToolError`, never counted as evidence |
| Make retries harmless | Both tools only read |
| Confirm destructive actions | Not needed: there are none |

```python
class search_web(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: Literal[tuple(WEB_TOPICS)]
```

The model picks a topic and code writes the query, so document text does not go into it. The company's sector and competitor names also appear in queries. A model reads web pages to produce them, so a hostile page can influence those few words.

Code: `agent/research.py`, `tools/web_search.py`

## State, nodes and edges

LangGraph models a workflow as a graph. A **node** does one job. The **state** is the data nodes share. An **edge** says which node runs next.

`Send` starts one research node per company at the same time. A reducer merges their results into one dictionary.

```python
research: Annotated[dict[str, CompanyResearch], lambda a, b: a | b]
```

Code: `graph.py`, `state.py`

## Grading retrieval

A similarity search always returns something, even when nothing is relevant. Matching the company name in the text is not enough: "Intel" is inside "intelligence".

This app does two things instead:

- Filters the search on company metadata.
- Asks a model which report fields the evidence can answer.

If there is no evidence, code answers "insufficient" without calling the model.

Code: `kb/retrieve.py`, `agent/grade.py`

## The agent chooses, code limits

The model decides which tool to call. Code decides what it may never do:

- The knowledge base is searched first.
- The model cannot change which company it is researching.
- Tool calls are capped, and one is reserved for the web. With `MAX_TOOL_CALLS=1`, or after a model or grader error, the web may not be tried.

## Resilient web calls

| Practice | In this app |
|---|---|
| Time limits | 20 seconds per request, 45 per search |
| Retry only what can recover | Connection errors, timeouts, 429 and 5xx |
| Back off with jitter | Parallel agents do not retry in step |
| Obey `Retry-After` | Give up if the wait does not fit the time limit |
| Circuit breaker | A rejected key stops further searches |
| No shared connection state | One HTTP session per thread |

Code: `tools/web_search.py`

## Prompt injection

Search results can contain instructions aimed at the model. Telling the model to ignore them helps but does not guarantee anything. Limits in code are what hold. [injection.md](injection.md) lists what they block and what stays open.

Code: `nodes/sanitize.py`

## Context budgets

A prompt has limited room. Cutting one long string at the end silently drops whoever came last. Each company gets its own budget instead.

Code: `nodes/report.py`

## Structured output

Asking for "REAL or FAKE" and parsing the text is fragile. A schema makes the model return typed fields.

Code: `nodes/company.py`, `contracts.py`

## Local models behave differently

- Ollama takes text for embeddings, not OpenAI token ids.
- A model may send a sentence where the schema asks for one word from a list. An error that lists the allowed values lets it correct itself.
- Some models cannot call tools. The app checks at startup.

Code: `llm.py`

## Testing agents without a model

Inject the model and the searches as arguments. Tests pass fakes that return scripted tool calls, including bad ones, and assert what the code did.

Code: `tests/test_research.py`
