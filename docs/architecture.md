# Architecture

A run is a [LangGraph](https://github.com/langchain-ai/langgraph) graph. The web app and the
command line start runs and answer them in the same way, through one class, `Runs`.

```mermaid
flowchart LR
    browser[Web app] -- "JSON, server-sent events" --> server[server.py]
    terminal[Command line] --> runs
    server --> runs[runs.py]
    runs --> graph_[graph/]
    runs --> db[(SQLite)]
    graph_ --> llm[llm.py] --> models[Groq or Ollama]
    graph_ --> search[search.py] --> web[Tavily or DuckDuckGo]
    graph_ --> markdown[markdown.py]
```

| Module | What it does |
|:--|:--|
| `schemas.py` | The data in a run, what a person can answer, and what the model is asked to fill in |
| `prompts.py` | Everything the model is told |
| `graph/planning.py` | Strategy, research, outline, and the two reviews |
| `graph/writing.py` | One writer per section, the check for failures, the copy edit |
| `llm.py` | Which models can be used, structured answers, streaming, readable errors |
| `search.py`, `reading.py` | Finding pages, reading them, picking the passages that matter |
| `markdown.py` | Citations, links, headings, and whether a copy edit may be kept |
| `runs.py` | Threads, saved state, and telling listeners what changed |
| `server.py`, `cli.py` | The two ways in |

## Decisions

**Code checks what the model is not good at.** The model picks sources by number and cites them by
label. Titles, dates and addresses always come from the search. Section numbers, order and lengths
are set by code. So a wrong answer can be a bad choice, but not an invented address.

**A review is an interrupt.** `review_strategy` and `review_outline` call LangGraph's `interrupt`,
so the state is on disk while the run waits. The answer can hold edits and a note. Notes are kept
and sent with every later prompt.

**One writer failing does not stop the others.** `write_section` catches its own errors, and
`check_sections` runs once all writers are done. If one failed, it asks the person, and sends only
the failed sections again. An error in any other step ends the run. "Try again" continues from the
last finished step.

**The copy edit is not trusted.** Code blocks are replaced by markers before the edit. Afterwards
the markers, section titles and citations must all still be there, and the length must be close. If
not, the draft is kept and the post says why. On a local model with a small context, the edit is
skipped when the post would not fit.

**The screen gets state, not steps.** Each change sends the whole run, and only text being written is
sent in pieces. A page that reconnects gets the current state first, so it can never be out of step.

**The page is one committed file.** `npm run build` writes `src/blog_agent/web/app.html`, so installing
the package needs no Node. CI fails if the file does not match its source. The online demo is the same
file, set to play recordings from `web/src/samples`.

**Public mode adds, and changes nothing else.** Runs have an owner, which is empty on your own computer.
`public.py` decides who is asking and what they may use, and `server.py` asks it before anything
starts. The limits are counted in SQLite, so a restart does not reset them. A run holds its place in
`line.py` only while it works, never while it waits for a person.

**A visitor is a cookie, not an account.** The cookie is random and only its hash is stored, so the
database does not let anyone in. Addresses are counted by a salted hash. Losing the cookie means losing
the posts, which is a fair price for asking nothing.

**A model on a gateway can be replaced.** A free model can be full or slow at any moment. `gateway.py`
moves on to the next one, but only while nothing has been written, so a section never changes voice in
the middle.

## Security

Without public mode, the app is made for one person on their own computer and has no login. It listens on `127.0.0.1` and
refuses requests with another host name or from another site, so a web page cannot use it or its keys.
Keys entered in the app stay in memory, and the app never sends them back to the page.

Web pages are untrusted. Their text is only ever quoted in a prompt, the model has no tools it could be
talked into using, and its Markdown is shown without running any HTML.
