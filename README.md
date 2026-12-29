<img alt="Blog Writing Agent. It plans. You edit. Then it writes." src="docs/images/banner.svg" width="100%">

<div align="center">

<br>

<a href="https://github.com/Darsh-Nandu/Blog-Writing-Agent/actions/workflows/ci.yml"><img alt="Tests" src="https://img.shields.io/github/actions/workflow/status/Darsh-Nandu/Blog-Writing-Agent/ci.yml?branch=main&style=flat-square&label=tests"></a>
<img alt="Python 3.11+" src="https://img.shields.io/badge/Python_3.11+-3776AB?style=flat-square&logo=python&logoColor=white">
<a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/License_MIT-2347c9?style=flat-square"></a>

<img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square&logo=langgraph&logoColor=white">
<img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white">
<img alt="React" src="https://img.shields.io/badge/React-20232A?style=flat-square&logo=react&logoColor=61DAFB">
<img alt="TypeScript" src="https://img.shields.io/badge/TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white">
<img alt="SQLite" src="https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white">
<img alt="Ollama" src="https://img.shields.io/badge/Ollama-000000?style=flat-square&logo=ollama&logoColor=white">
<img alt="Groq" src="https://img.shields.io/badge/Groq-F55036?style=flat-square">
<img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white">

**[Try it live](https://blog-agent-152-70-79-92.sslip.io)** &nbsp;|&nbsp; **[Recorded run](https://darsh-nandu.github.io/Blog-Writing-Agent/)** &nbsp;|&nbsp; **[Quick start](#quick-start)** &nbsp;|&nbsp; **[How it works](#how-it-works)** &nbsp;|&nbsp; **[Architecture](#architecture)** &nbsp;|&nbsp; **[Reference](#reference)**

</div>

## Overview

Blog Writing Agent turns a topic into a researched blog post in Markdown. It decides whether the topic needs
a web search, reads the pages it finds, drafts an outline, writes the sections in parallel and copy-edits the
result.

Most writing agents run from prompt to post in one go, so a wrong turn early on spoils everything after it. This
one **stops twice**: before it searches and before it writes. You can change the searches, rewrite any part of the
outline, or leave a note and have the step done again. What you change is what the next step works from.

**[Write a post on the live app](https://blog-agent-152-70-79-92.sslip.io)**, with no account and no key. It also runs on your own computer, with a
local model through Ollama, a hosted one through Groq, or any server that speaks the OpenAI API.

### Features

| Feature | What it means |
|:--|:--|
| **Human review** | Two stops where you edit the plan itself, not a chat about it. A run waits as long as you need. |
| **Research that is read** | It opens the pages it picks and gives each writer the passages about its own section, not only titles and links. |
| **Checked citations** | Sources are numbered. A link to a page the search did not return is removed, and you are told. |
| **Parallel writing** | Each section has its own writer. You watch all of them work, live. |
| **Contained failures** | If one section fails, the others are kept and only that one is tried again. |
| **Guarded copy edit** | An edit that loses a section, a source or a code block is thrown away, and the draft is kept. |
| **Saved runs** | Every finished step is stored. Stop a run or close the app, and carry on later. |
| **No key required** | With Ollama and DuckDuckGo it needs no account at all. Groq and Tavily are optional. |
| **Safe to share** | Public mode gives every visitor private posts, fair limits and a place in line. It runs the live app. |
| **App and terminal** | A web app with light and dark themes that also fits a phone, and a command line for scripts. |

## A run, step by step

<table>
<tr>
<td width="42%" valign="top"><h3>1. Check the research plan</h3><p>The agent says whether the topic needs a search and suggests what to look for. Change how far back it looks, and edit, add or remove searches.</p><p><b>Your turn.</b> Go on, or write a note and have it plan again.</p></td>
<td width="58%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/step-research-dark.png"><img alt="Choosing how far back to search, and the searches" src="docs/images/step-research-light.png" width="480"></picture></td>
</tr>
<tr>
<td width="42%" valign="top"><h3>2. Edit the outline</h3><p>Each section has a title, key points, a length and a switch for code examples. Rename, reorder, add or remove them. Your changes turn blue.</p><p><b>Your turn.</b> You can also go back to the research plan.</p></td>
<td width="58%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/step-outline-dark.png"><img alt="A section title changed by hand, shown in blue" src="docs/images/step-outline-light.png" width="480"></picture></td>
</tr>
<tr>
<td width="42%" valign="top"><h3>3. Watch it write</h3><p>All sections are written at the same time and appear as they are written. If one fails, choose to try it again or leave it out.</p></td>
<td width="58%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/step-writing-dark.png"><img alt="Four sections being written at the same time" src="docs/images/step-writing-light.png" width="480"></picture></td>
</tr>
<tr>
<td width="42%" valign="top"><h3>4. Check and publish</h3><p>A copy edit joins the sections. Copy or download the Markdown. Beside it are the sources, and a list of things to check before you publish.</p></td>
<td width="58%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/step-post-dark.png"><img alt="A finished post with numbered citations" src="docs/images/step-post-light.png" width="480"></picture></td>
</tr>
</table>

## Quick start

**1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).** It brings the right Python version with it.

**2. Get a model.**

| Where it runs | Set up | Good to know |
|:--|:--|:--|
| Your computer | Install [Ollama](https://ollama.com/download), then run `ollama pull qwen3.5:4b` | Free and private. Slow without a graphics card. |
| Groq | Make a [free key](https://console.groq.com/keys). The app asks for it. | Fast, with larger models. Prompts are sent to Groq. |

**3. Start the app.** It opens at http://localhost:8000.

```bash
uvx --from git+https://github.com/Darsh-Nandu/Blog-Writing-Agent blog-agent
```

Web search works right away through DuckDuckGo. Add a [Tavily](https://app.tavily.com) key to use Tavily instead.

### In the terminal

```bash
uv tool install git+https://github.com/Darsh-Nandu/Blog-Writing-Agent
```

```bash
blog-agent write "SQLite or Postgres for a small web app" --length short
```

It asks before going on, like the app. `--yes` accepts every step, `--output` names the file and
`--model` picks a model. `blog-agent models` lists the ones you can use.

## How it works

The agent is a [LangGraph](https://github.com/langchain-ai/langgraph) graph. At the yellow steps it waits for you.
The dotted lines show where a run can go back, or skip the search.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/graph-dark.svg"><img alt="Plan, you check the plan, research, outline, you edit the outline, write the sections at the same time, edit. You can have the plan or the outline done again, and skip the search." src="docs/images/graph-light.svg" width="100%"></picture>

### 1. Planning the research

The model puts the topic in one of three groups. You can pick another.

| Research | Suggested for | What happens |
|:--|:--|:--|
| **None** | Fundamentals and theory | The outline and post are written from memory |
| **The last year** | Tools, versions and comparisons | Up to six searches over the last 365 days |
| **The last week** | News | Searches news from the last 7 days, or 31 if the week was quiet |

### 2. Research

1. The searches run at the same time and return up to six pages each. The same page found twice counts once.
2. The model picks the pages to rely on, by number. The post gets between four and eight, if that many were found.
3. Every picked page is opened. Menus and link lists are dropped, and the passages that share the most telling words
   with the topic are kept. This is plain code, so it costs no model call.
4. A page that cannot be opened still counts, with the search result as its text.

If the search fails, finds one source only or finds undated news, the outline screen says so.

### 3. Outline

The length you choose sets the size of the post. The model's section lengths are scaled to add up to it.

| Length | Sections | Words, about |
|:--|:--|:--|
| Short | 3 or 4 | 700 |
| Standard | 5 or 6 | 1,400 |
| Long | 7 to 9 | 2,600 |

### 4. Writing

Each writer is told what the other sections cover, and gets your notes and the source passages that fit its own
section. It cites with labels such as `[S3]`, which code later turns into numbered links.

### 5. Copy edit

The model reads the whole post once more to smooth the joins and cut repetition. Code blocks are swapped for markers
first, so it cannot touch them. The edit is used only if all of these hold:

- every code block is still there, in the same order
- the section titles are unchanged
- the same sources are cited
- the length changed by 30% or less

If not, you get the draft as it was written, with a note that says why.

## What you get

This is from the recorded run, shortened here:

```markdown
# Upgrade to Python 3.15: Faster Startups, New Built-ins, and UTF-8 Defaults

## Why Upgrade Now: Performance Gains and Stability

Python 3.15 was released on October 9, 2026 [[1]](https://docs.python.org/3/whatsnew/3.15.html).

...

## Sources

1. [What’s new in Python 3.15 — Python 3.15.3 documentation](https://docs.python.org/3/whatsnew/3.15.html)
```

It used `qwen3.5:4b`, a small model, on a laptop without a graphics card, writing one section at a time:

| Planning | Research | Outline | Four sections | Copy edit | Total |
|:--|:--|:--|:--|:--|:--|
| 15 s | 31 s | 2 min 25 s | 4 min 48 s | 2 min 58 s | **11 min** for 869 words |

### What to check yourself

| The code makes sure that | You should still check |
|:--|:--|
| Every link is a page the search returned | That the page says what the post claims |
| Your section titles and order are kept | That code examples run. They are never tested. |
| A failed section is never left out silently | Anything written without a search |

The model matters. In the recorded run, the small model got the main changes in Python 3.15 right but showed old
syntax as new. Asked about Bloom filters without a search, it got the formula wrong. Let a small model search, or use a
larger one.

## Architecture

```mermaid
flowchart LR
    browser[Web app<br>React] -- "JSON, live events" --> server[server.py<br>FastAPI]
    terminal[Command line<br>cli.py] --> runs
    server --> runs[runs.py<br>one thread per run]
    runs --> steps[graph/<br>LangGraph]
    runs --> db[(SQLite)]
    steps --> llm[llm.py<br>gateway.py] --> models[Ollama, Groq or<br>an OpenAI-style API]
    steps --> search[search.py<br>reading.py] --> web[DuckDuckGo<br>or Tavily]
    steps --> markdown[markdown.py]
```

| Part | Built with | What it does |
|:--|:--|:--|
| Agent | LangGraph | Runs the steps, waits for people, sends out the writers |
| Models | Ollama, Groq, OpenAI-style APIs | Fills in schemas for the plan, streams text for the post |
| Research | DuckDuckGo, Tavily | Finds pages, opens them, keeps the passages that matter |
| Server | FastAPI, server-sent events | Sends each change to the page as it happens |
| Web app | React, TypeScript, Vite | One HTML file inside the package, so users need no Node |
| Storage | SQLite | Keeps every run and its last finished step |
| Command line | Typer, Rich | The same runs, without a browser |

### Design decisions

- **A review is a graph interrupt.** The run is on disk while it waits, so nothing has to stay open. Your answer goes
  into the graph's state, and your notes go into every later prompt.
- **The model chooses, code keeps the facts.** It picks sources by number and cites them by label. Titles, dates and
  addresses always come from the search, so a wrong answer can be a poor choice but not an invented address.
- **What the model fills in has its own types.** Its drafts are separate from the data the app uses, and pass through
  checks on the way.
- **One failed writer does not stop the others.** Each one catches its own errors, and a later step decides what to do.
- **The page gets state, not steps.** Each change sends the whole run, and only new text is sent in pieces. A page that
  reconnects is right again at once.

[docs/architecture.md](docs/architecture.md) goes further into each one.

### Privacy and security

- **What leaves your computer:** searches, and visits to the pages found. With Groq, also the prompts, which hold your
  topic, notes and source passages.
- **Keys** entered in the app are kept in memory until it closes. They are not saved or sent back to the page.
- **The server** listens on your computer only, and refuses requests from other sites and unknown host names. It has no
  login, so use [public mode](#public-mode) before you put it on a public address.
- **Web pages are not trusted.** Their text is only quoted in prompts, the model has no tools it could misuse, and HTML
  in its Markdown is never run.

### Public mode

The live app is this same package with `BLOG_AGENT_PUBLIC=true`. Strangers can then share it safely:

| Concern | What it does |
|:--|:--|
| **Private posts** | A random cookie marks each visitor. Only that browser can list, open or delete its posts, and they are deleted after 7 days. |
| **Fair use** | 3 posts a day for each visitor, 6 for each network and 20 for everyone. A post can only be sent back so many times. |
| **Busy times** | Two runs work at once. The others wait in line, in order, and see their place. |
| **Slow or full models** | A model that does not answer is replaced by the next one, and rests for 5 minutes. |
| **Own key** | Visitors can bring a Groq key for more or longer posts. It is held in memory, for their runs only. |
| **The server's keys** | Never sent to a page, and nobody can change them or pick what they are used for. |
| **The server's network** | Pages are only read from public addresses, checked again after every redirect. |

[deploy/](deploy/README.md) has the script that puts it on a server, and goes back by itself if the new version fails.

### Project layout

```
src/blog_agent/
  graph/
    planning.py   research plan, search, outline and the two reviews
    writing.py    section writers, the check for failures, the copy edit
    state.py      what a run holds, and what its steps can use
  schemas.py      the data in a run, your answers, the model's drafts
  prompts.py      everything the model is told
  llm.py          Ollama and Groq, structured answers, streaming, clear errors
  gateway.py      any OpenAI-style API, with models to fall back on
  search.py       DuckDuckGo and Tavily
  reading.py      picks the passages of a page that matter
  markdown.py     citations, links, and whether an edit may be kept
  runs.py         threads, saved runs, live updates
  line.py         the line for a place, when only a few runs may work
  public.py       public mode: visitors, limits and their own keys
  server.py       the API behind the web app
  cli.py          the command line
web/              the web app, built into the package
tests/            tests that need no network and no model
deploy/           put public mode on a server
scripts/          record a run, build the online demo
docs/             architecture and decisions
```

## Reference

### Commands

| Command | What it does |
|:--|:--|
| `blog-agent` | Opens the web app |
| `blog-agent serve` | The same, with `--host`, `--port`, `--no-open` and `--allow-host` |
| `blog-agent write TOPIC` | Writes a post in the terminal |
| `blog-agent models` | Lists the models you can use now |

| Option for `write` | Default | What it is |
|:--|:--|:--|
| `--audience` | | Who the post is for |
| `--length` | `standard` | `short`, `standard` or `long` |
| `--provider` | The first that is ready | `gateway`, `groq` or `ollama` |
| `--model` | The first on offer | Which model to use |
| `--output`, `-o` | The title of the post | File to write |
| `--yes`, `-y` | Off | Accept every step |

### Settings

| Name | Default | What it is |
|:--|:--|:--|
| `GROQ_API_KEY` | | For models on Groq |
| `TAVILY_API_KEY` | | For search with Tavily |
| `BLOG_AGENT_OLLAMA_URL` | `http://127.0.0.1:11434` | Where Ollama runs |
| `BLOG_AGENT_OLLAMA_CONTEXT` | `8192` | Tokens a local model may read and write at once |
| `BLOG_AGENT_MAX_PARALLEL` | `4` | Sections written at the same time |
| `BLOG_AGENT_HOME` | `~/.blog-agent` | Where your posts are kept |
| `BLOG_AGENT_GATEWAY_URL` | | A server that speaks the OpenAI API, such as `http://127.0.0.1:1234/v1` |
| `BLOG_AGENT_GATEWAY_KEY` | | Its key, if it needs one |
| `BLOG_AGENT_GATEWAY_MODELS` | All it has | Models to use there, best first, with commas. The rest are fallbacks. |
| `BLOG_AGENT_PUBLIC` | `false` | Turns on [public mode](#public-mode) |
| `BLOG_AGENT_PUBLIC_POSTS` | `3` | Free posts a day for one visitor |
| `BLOG_AGENT_PUBLIC_POSTS_PER_ADDRESS` | `6` | The same, for one network |
| `BLOG_AGENT_PUBLIC_POSTS_TOTAL` | `20` | The same, for everyone together |
| `BLOG_AGENT_PUBLIC_RUNNING` | `2` | Runs that work at the same time |
| `BLOG_AGENT_PUBLIC_KEEP_DAYS` | `7` | Days until a post is deleted |

All are optional. Set them in the environment, or in a `.env` file like [.env.example](.env.example).

<details>
<summary><b>HTTP API</b></summary>
<br>

The web app uses this API. Interactive docs are at `/docs` while the app runs.

| Request | What it does |
|:--|:--|
| `GET /api/setup` | Which models and search can be used |
| `PUT /api/keys` | Use a key until the app closes |
| `GET /api/health` | Whether the server works |
| `GET /api/runs` | List runs |
| `POST /api/runs` | Start one, from a topic, length, provider and model |
| `GET /api/runs/{id}` | The whole run |
| `GET /api/runs/{id}/events` | The run and every change to it, as server-sent events |
| `POST /api/runs/{id}/answer` | Answer a review |
| `POST /api/runs/{id}/stop` | Stop it where it is |
| `POST /api/runs/{id}/retry` | Carry on after a stop or an error |
| `DELETE /api/runs/{id}` | Delete it |

</details>

<details>
<summary><b>Run it with Docker</b></summary>
<br>

```bash
docker build -t blog-agent .
```

```bash
docker run --rm -p 127.0.0.1:8000:8000 -v blog-agent:/data --add-host host.docker.internal:host-gateway -e GROQ_API_KEY blog-agent
```

Open http://localhost:8000. There is no login, so keep the `127.0.0.1`. To share it, see [deploy/](deploy/README.md).

</details>

<details>
<summary><b>Common problems</b></summary>
<br>

| What you see | What to do |
|:--|:--|
| Ollama is not running | Start Ollama, then choose "Check again" |
| Ollama is running but has no models yet | Run `ollama pull qwen3.5:4b` |
| Groq's rate limit was reached | Wait a minute and try again. The run continues where it was. |
| The model did not answer in the expected form | Try again, or pick a larger model |
| DuckDuckGo is not answering right now | Wait a little, or add a Tavily key |
| Stop takes a while | A local model finishes reading its prompt first. The run is kept. |
| Port 8000 is in use | Run `blog-agent serve --port 8001` |

</details>

## Development

```bash
git clone https://github.com/Darsh-Nandu/Blog-Writing-Agent && cd Blog-Writing-Agent && uv sync
```

| To | Run |
|:--|:--|
| Start the app | `uv run blog-agent` |
| Test | `uv run pytest -n auto` |
| Lint and check types | `uv run ruff check . && uv run mypy` |
| Build the page into the package | `npm install && npm run build` in `web/` |

To work on the page, run `uv run blog-agent serve --no-open`, then `npm run dev` in `web/`.

The tests use a scripted model and search, so they are quick and give the same result every time. They cover the graph
with its ways back, the model and search clients against stand-in servers, citation and copy-edit checks, the API, the
command line, and the whole app in a real browser. GitHub runs them on Python 3.11, 3.12 and 3.13, requires 90%
coverage, checks types with mypy in strict mode, and builds and starts the Docker image.

## Version history

| Version | What it added |
|:--|:--|
| [1](https://github.com/Darsh-Nandu/Blog-Writing-Agent/tree/769c6db/BWA_1.0) | A LangGraph pipeline that writes sections in parallel |
| [2](https://github.com/Darsh-Nandu/Blog-Writing-Agent/tree/769c6db/BWA_2.0) | A structured outline, with a goal and a length for each section |
| [3](https://github.com/Darsh-Nandu/Blog-Writing-Agent/tree/769c6db/BWA_3.0) | Routing, web research and citations |
| [4](https://github.com/Darsh-Nandu/Blog-Writing-Agent/tree/769c6db/BlogAgent-Final) | Two checkpoints, a Streamlit app, Groq and Ollama |
| 5 | One package, a new app, edits that count, saved runs, tests |

[CHANGELOG.md](CHANGELOG.md) lists what changed in version 5.

## License

[MIT](LICENSE)
