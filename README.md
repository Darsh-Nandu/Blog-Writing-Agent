# Blog Writing Agent

[![CI](https://github.com/Darsh-Nandu/Blog-Writing-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Darsh-Nandu/Blog-Writing-Agent/actions/workflows/ci.yml)

Give it a topic. It plans the research and the outline, **stops for your edits**, then writes the post
with numbered sources. It runs on your computer, with a local model or a free Groq key.

**[Watch a recorded run in your browser](https://darsh-nandu.github.io/Blog-Writing-Agent/)**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/outline-dark.png">
  <img alt="The outline of a post, open for editing, with its sources in the margin" src="docs/images/outline-light.png">
</picture>

## Start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and one model.

**On your computer:** install [Ollama](https://ollama.com/download) and get a model.

```bash
ollama pull qwen3.5:4b
```

**Or on Groq:** [make a free key](https://console.groq.com/keys). The app asks for it.

Then start the app. It opens in your browser.

```bash
uvx --from git+https://github.com/Darsh-Nandu/Blog-Writing-Agent blog-agent
```

Web search works without a key, through DuckDuckGo. With a [Tavily](https://app.tavily.com) key it uses
Tavily instead.

## How it works

```mermaid
flowchart LR
    topic([Topic]) --> strategy[Plan the<br>research]
    strategy --> you1{{You check<br>the searches}}
    you1 --> research[Search and<br>read pages]
    you1 -- no search needed --> outline
    research --> outline[Draft an<br>outline]
    outline --> you2{{You edit<br>the outline}}
    you2 --> w1[Write section 1]
    you2 --> w2[Write section 2]
    you2 --> w3[Write section 3]
    w1 & w2 & w3 --> edit[Copy-edit<br>the whole]
    edit --> post([Post])
    classDef you fill:#ffe45e,stroke:#151a26,color:#151a26
    class you1,you2 you
```

It is a [LangGraph](https://github.com/langchain-ai/langgraph) graph. At the yellow steps it waits for
you, for as long as you like. Change anything, or write a note and have the step done again. You can
close the app and carry on another day.

For each topic it suggests one of three kinds of research, and you can pick another:

| Research | Suggested for | What it does |
|:--|:--|:--|
| None | Fundamentals, theory | Writes from memory |
| The last year | Tools, versions, comparisons | Searches, then reads the best pages |
| The last week | News | The same, and looks back a month if the week was quiet |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/post-dark.png">
  <img alt="A finished post with its sources and things to check in the margin" src="docs/images/post-light.png">
</picture>

## What you can rely on, and what you can't

Code enforces these, whatever the model does:

- **Every link in the post is a page the search returned.** Any other link is removed, and you are told.
- **Nothing is lost quietly.** If a section fails, it stops and asks. If the copy edit drops a section, a
  source or a code block, the edit is thrown away.
- **Your outline is what gets written.** Titles and order stay as you left them.

These are still up to you:

- **Facts.** A source is a real page, but the model can misread it. Open the ones that matter.
- **Code examples.** They are not run. Try them before you publish.

The model makes a big difference. The recorded run uses a small one, with 4B parameters. With six
sources it got the main changes in Python 3.15 right, but showed old syntax as new. Asked about Bloom
filters without a search, it got the formula wrong. Let a small model search, or use a larger one.

## In the terminal

Install it once, so that `blog-agent` is always there:

```bash
uv tool install git+https://github.com/Darsh-Nandu/Blog-Writing-Agent
```

```bash
blog-agent write "SQLite or Postgres for a small web app" --length short
```

It shows the plan and the outline, and asks before going on. Add `--yes` to accept both, `--output` to
name the file, or `--model` to pick a model. `blog-agent models` lists the ones you can use.

## Settings

All are optional. Set them in the environment, or in a `.env` file in the folder you start from. See
[.env.example](.env.example).

| Name | Default | What it is |
|:--|:--|:--|
| `GROQ_API_KEY` | | For models on Groq |
| `TAVILY_API_KEY` | | For search with Tavily |
| `BLOG_AGENT_OLLAMA_URL` | `http://127.0.0.1:11434` | Where Ollama runs |
| `BLOG_AGENT_OLLAMA_CONTEXT` | `8192` | Tokens a local model may read and write at once |
| `BLOG_AGENT_MAX_PARALLEL` | `4` | Sections written at the same time |
| `BLOG_AGENT_HOME` | `~/.blog-agent` | Where your posts are kept |

<details>
<summary>With Docker</summary>

```bash
docker build -t blog-agent .
```

```bash
docker run --rm -p 127.0.0.1:8000:8000 -v blog-agent:/data --add-host host.docker.internal:host-gateway -e GROQ_API_KEY blog-agent
```

Open http://localhost:8000. There is no login, so keep the `127.0.0.1`.

</details>

## Development

```bash
git clone https://github.com/Darsh-Nandu/Blog-Writing-Agent && cd Blog-Writing-Agent && uv sync
```

```
src/blog_agent/   the package: graph, models, search, server, command line
web/              the web app (React, TypeScript), built into the package
tests/            run without a network or a model
scripts/          record a run, build the online demo
docs/             how it is put together, and why
```

| To | Run |
|:--|:--|
| Start the app | `uv run blog-agent` |
| Test | `uv run pytest -n auto` |
| Lint and check types | `uv run ruff check . && uv run mypy` |
| Work on the page | `uv run blog-agent serve --no-open`, then `npm install && npm run dev` in `web/` |
| Build the page into the package | `npm run build` in `web/` |

[docs/architecture.md](docs/architecture.md) explains the parts and the decisions behind them.

## How it got here

| Version | What it added |
|:--|:--|
| [1](https://github.com/Darsh-Nandu/Blog-Writing-Agent/tree/769c6db/BWA_1.0) | A LangGraph pipeline that writes sections in parallel |
| [2](https://github.com/Darsh-Nandu/Blog-Writing-Agent/tree/769c6db/BWA_2.0) | A structured outline, with a goal and a length for each section |
| [3](https://github.com/Darsh-Nandu/Blog-Writing-Agent/tree/769c6db/BWA_3.0) | Routing, web research and citations |
| [4](https://github.com/Darsh-Nandu/Blog-Writing-Agent/tree/769c6db/BlogAgent-Final) | Two checkpoints, a Streamlit app, Groq and Ollama |
| 5 | One package, a new app, edits that count, saved runs, tests |

[MIT License](LICENSE)
