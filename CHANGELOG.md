# Changelog

## 5.2.0

### Changed

- Screens turn into each other: the sheet, the titles and the topic move to their next place.
- The step bar stays in reach, slides from step to step and shows how much is written.
- The first page shows what a run does while you scroll, with a real recorded run.
- With "reduce motion" set in the system, nothing moves.

### Fixed

- The button on the first page is no longer grey without a reason. It says what is missing.
- The field for the topic looks like one, so the topic no longer ends up in the field for readers.
- On a phone the list of your posts no longer runs off the left side.
- Long titles in that list wrap, so the button to delete a post stays in sight.

## 5.1.0

### Added

- Public mode, which runs the live app: private posts, limits, a line to wait in, and visitors' own keys.
- Models from any server that speaks the OpenAI API, with others to fall back on.
- A deploy script that returns to the last version when the new one does not answer.

### Fixed

- "What is new in" a version searches the last year. It used to search only the last week.
- The copy edit is told how much must be left, so good edits are no longer thrown away as too short.
- Formulas are written as code instead of LaTeX, which the page does not show.
- Pages are only read from public addresses, also after a redirect.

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
