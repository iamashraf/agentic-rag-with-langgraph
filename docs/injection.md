# Prompt injection

Web pages can contain instructions aimed at the model. The app limits what an obedient model can do. It does not make injection impossible.

## Blocked in code

These hold even if the model obeys the page. Tests: `tests/test_injection.py`, `tests/test_research.py`, `tests/test_hardening.py`.

| Attack | Defence |
|---|---|
| The report states something in the model's own words, such as a reversed claim or a verdict | The report model only picks quotes. Code prints the source's own text in quotation marks |
| A pick that cuts off "not" or a condition | Code prints the whole sentences around the pick |
| A page renames the company you asked about | The name is your input, never model output |
| A quote cut out of a longer word, or joined from two passages | Whole words, from one passage |
| Page tells the grader to pass | The grader reads your documents only |
| Page steers which searches the agent runs | The tool-calling model gets only a result count for a web search |
| Links, images, HTML or terminal codes in the report | Links and terminal codes are removed. `<` is escaped, so HTML shows as text |
| Forged headings or source lists | Code writes the report's structure. Stray text is dropped |
| A table row citing another company's source | Dropped |
| A competitor planted by one website | Needs two sites, or your documents |
| A web-found competitor looks as trusted as one you know | Code labels it "(unverified, found on the web)" when your documents have nothing on it |
| Document text sent out in a web query | The query comes from a fixed topic list |
| Page puts its own words in the sector | The sector comes from a fixed list |

## Still open

| What a page can still do | Why | To investigate |
|---|---|---|
| Be quoted, even if the quote is an order to the reader | The quote is real. Its source is listed | Source allowlists |
| State false facts | The app does not check truth | Source reputation |
| Influence which quotes the writer picks, and which table cell they land in | The report model reads the page | Rank quotes in code |
| Get a sentence printed without the context that changes it, such as "This rumour is false." before it | Only the sentences holding the pick are printed. Sentence breaks are guessed from punctuation, and search snippets can start or end mid-sentence | Print neighbouring sentences |
| Influence competitor names | A model reads pages to name them. Two sites look independent. A name can be up to 6 words, and reaches the search and grading prompts. The report labels ones your documents do not know | Source allowlists |
| Pick which listed sector the company gets, or have it judged not real | The profile model reads pages | Source allowlists |
| Fill a field with a useless page | Any search with results covers its field | Better sources |

A summary line can also cite any company's source. Your own documents are read by every research model, so treat them as trusted input.

## Starting points

- OWASP Top 10 for LLM Applications, LLM01 Prompt Injection
- Simon Willison, "The Dual LLM pattern"
- Google DeepMind, "Defeating Prompt Injections by Design" (CaMeL)
