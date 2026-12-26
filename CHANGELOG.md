# Changelog

## 5.0.0

Rewritten as one installable package with a new web app. The four version folders are gone from
the tree and stay in the [history](https://github.com/Darsh-Nandu/Blog-Writing-Agent/tree/769c6db).

### Fixed

- Notes written at a checkpoint now change what happens next. They were saved and never read.
- News posts have sources again. Every result without a date was thrown away, and the search
  returned none of the dates.
- Sections are written at the same time. Version 4 wrote them one after another.
- Writers see what a source says. They used to get only its title and address.
- The model list comes from the provider. Groq lists all four models of the old list as shut down.
- A section that fails stops the run and can be tried again. It used to be missing from the post.
- "Copy" copies, and keys are no longer shared through environment variables or sent to the page.

### Added

- Edit the searches, and every part of the outline, before the agent goes on.
- Web search without a key, through DuckDuckGo. Tavily is used when there is a key for it.
- The agent reads the pages it picks and gives each writer the passages about its section.
- Links can only point to pages the search returned. Others are removed and reported.
- The copy edit is thrown away if it loses a section, a source or a code block.
- Runs are saved: close the app, or stop a run, and carry on later.
- A command line, a Docker image, tests and an online demo with recorded runs.

### Removed

- The Streamlit app.
