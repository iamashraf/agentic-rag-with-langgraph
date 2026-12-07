# Prompt injection

Web pages can contain instructions aimed at the model. This page lists what the app blocks and what it does not.

## Blocked in code

These hold even if the model obeys the page. Tests: `tests/test_injection.py`, `tests/test_research.py`, `tests/test_hardening.py`.

| Attack | Defence |
|---|---|
| Links, images, HTML or terminal codes in the report | Links and terminal codes are removed. `<` is escaped, so HTML shows as text |
| Claim with no basis in its cited source | It needs a word-for-word quote, matching numbers and shared words. A reversed meaning still passes (see Still open) |
| Forged headings or source lists | Code writes the report's structure; stray text is dropped |
| A table row citing another company's source | Dropped |
| A competitor planted by one website | Needs two sites, or your documents |
| Document text sent out in a web query | The query comes from a fixed topic list |
| Long instructions passed on as a company or sector name | Dropped unless they look like a short name |

## Still open

| Attack | Why it still works | To investigate |
|---|---|---|
| Claim that twists its quote, such as adding "not" | The check compares words, not meaning | Entailment checking with a second model |
| Insight that does not follow from its quote | Insights are the model's reading; only the quote is checked | Same, or drop insights |
| Page tells the grader to pass | The grader is a model reading that page | Grade each source alone, dual LLM pattern |
| Attacker with two websites plants a competitor (no test) | Two sites look independent | Source allowlists |
| Page influences the sector or competitor words in a web query (no test) | Those names come from a model that read web pages | Allowlist of sectors |
| Page states false facts (no test) | The quote is real | Source allowlists and reputation |
| Page steers which searches the agent runs (no test) | The model chooses tools from what it read | CaMeL: plan before reading untrusted data |

The first three have expected failures in `tests/test_injection_open.py`.

## Starting points

- OWASP Top 10 for LLM Applications, LLM01 Prompt Injection
- Simon Willison, "The Dual LLM pattern"
- Google DeepMind, "Defeating Prompt Injections by Design" (CaMeL)
