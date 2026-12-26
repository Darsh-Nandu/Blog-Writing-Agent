import { useEffect, useState, type FormEvent } from "react";
import { api } from "./api";
import { SAMPLES } from "./samples";
import type { Brief, Length, Provider, ProviderId, Setup } from "./types";
import { Grow, Heading, LENGTHS, Problem, useTask } from "./ui";

const IDEAS = [
  "What is new in Python 3.15",
  "SQLite or Postgres for a small web app",
  "What changed in open-source LLMs this month",
];
const NAMES: Record<ProviderId, string> = { groq: "Groq", ollama: "Ollama, on this computer" };

export function Start({ setup, onSetup, from, onStart }: {
  setup: Setup | null;
  onSetup: (setup: Setup) => void;
  from?: Brief;
  onStart: (id: string) => void;
}) {
  const [topic, setTopic] = useState(from?.topic ?? "");
  const [audience, setAudience] = useState(from?.audience ?? "");
  const [length, setLength] = useState<Length>(from?.length ?? "standard");
  const [model, setModel] = useState(() => localStorage.getItem("model") ?? "");
  const task = useTask();

  const ready = setup?.providers.filter((p) => p.ready) ?? [];
  const choices = ready.flatMap((p) => p.models.map((m) => `${p.id}:${m}`));
  const chosen = choices.includes(model) ? model : (choices[0] ?? "");

  const submit = (event: FormEvent) => {
    event.preventDefault();
    void task.run(async () => {
      const at = chosen.indexOf(":");
      localStorage.setItem("model", chosen);
      const run = await api.start({
        topic,
        audience,
        length,
        provider: chosen.slice(0, at) as ProviderId,
        model: chosen.slice(at + 1),
      });
      onStart(run.id);
    });
  };

  return (
    <>
      <form className="sheet" onSubmit={submit}>
        <Heading>What should the post be about?</Heading>
        <Grow
          className="topic"
          aria-label="Topic"
          placeholder="A topic, a question or a working title"
          value={topic}
          maxLength={500}
          autoFocus
          onChange={(e) => setTopic(e.target.value.replace(/\n/g, " "))}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              e.currentTarget.form?.requestSubmit();
            }
          }}
        />
        {!topic && (
          <div className="ideas">
            <p>For example</p>
            {IDEAS.map((idea) => (
              <button key={idea} type="button" className="link" onClick={() => setTopic(idea)}>
                {idea}
              </button>
            ))}
          </div>
        )}

        <label className="field">
          <span>
            Who is it for? <small>Optional</small>
          </span>
          <input
            value={audience}
            maxLength={200}
            placeholder="Backend developers who have never used one"
            onChange={(e) => setAudience(e.target.value)}
          />
        </label>

        <fieldset className="field">
          <legend>How long?</legend>
          <div className="segments">
            {(Object.keys(LENGTHS) as Length[]).map((key) => (
              <label key={key}>
                <input type="radio" name="length" checked={length === key} onChange={() => setLength(key)} />
                <span>
                  {LENGTHS[key].name} <small>about {LENGTHS[key].words.toLocaleString("en")} words</small>
                </span>
              </label>
            ))}
          </div>
        </fieldset>

        {setup && ready.length > 0 && (
          <label className="field">
            <span>Which model writes it?</span>
            <select value={chosen} onChange={(e) => setModel(e.target.value)}>
              {ready.map((p) => (
                <optgroup key={p.id} label={NAMES[p.id]}>
                  {p.models.map((m) => (
                    <option key={m} value={`${p.id}:${m}`}>
                      {m}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </label>
        )}
        {setup && ready.length === 0 && <Connect providers={setup.providers} onSetup={onSetup} />}

        <Problem>{task.error}</Problem>
        <div className="actions">
          <button className="primary" disabled={!chosen || topic.trim().length < 3 || task.busy}>
            {task.busy ? "Starting…" : "Plan the post"}
          </button>
          <p>You check the research and the outline before anything is written.</p>
        </div>
      </form>

      <aside className="margin">
        <section>
          <h2>How it goes</h2>
          <ol className="how">
            <li>It decides whether to search the web. <b>You check the searches.</b></li>
            <li>It drafts an outline from what it found. <b>You edit it.</b></li>
            <li>It writes all sections at once, then copy-edits the whole.</li>
            <li>You get Markdown with numbered sources.</li>
          </ol>
        </section>
        {SAMPLES.length > 0 && (
          <section>
            <h2>See one first</h2>
            <ul className="plain">
              {SAMPLES.map((s) => (
                <li key={s.name}>
                  <a href={`#/sample/${s.name}`}>{s.topic}</a>
                  <small>Recorded run</small>
                </li>
              ))}
            </ul>
          </section>
        )}
        {setup && <KeysForm setup={setup} onSetup={onSetup} />}
      </aside>
    </>
  );
}

function Connect({ providers, onSetup }: { providers: Provider[]; onSetup: (setup: Setup) => void }) {
  const problem = (id: ProviderId) => providers.find((p) => p.id === id)?.problem;
  const task = useTask();
  const check = () => task.run(async () => onSetup(await api.setup()));

  // Notice a model that was started in another window.
  useEffect(() => {
    const look = () => void api.setup().then(onSetup, () => undefined);
    window.addEventListener("focus", look);
    return () => window.removeEventListener("focus", look);
  }, [onSetup]);

  return (
    <div className="connect">
      <h2>It needs a model to write with</h2>
      <div>
        <h3>On this computer, free and private</h3>
        <p>
          Install <a href="https://ollama.com/download" target="_blank" rel="noreferrer">Ollama</a>, then run:
        </p>
        <pre>ollama pull qwen3.5:4b</pre>
        <p className="quiet">{problem("ollama")}</p>
        <button type="button" disabled={task.busy} onClick={() => void check()}>
          Check again
        </button>
      </div>
      <div>
        <h3>On Groq, fast</h3>
        <p>
          Paste a key. You can <a href="https://console.groq.com/keys" target="_blank" rel="noreferrer">make one for free</a>.
        </p>
        <KeyField name="groq" label="Groq key" onSetup={onSetup} />
        <p className="quiet">{problem("groq")}</p>
      </div>
    </div>
  );
}

function KeysForm({ setup, onSetup }: { setup: Setup; onSetup: (setup: Setup) => void }) {
  const groq = setup.providers.find((p) => p.id === "groq")!;
  const ollama = setup.providers.find((p) => p.id === "ollama")!;
  return (
    <section>
      <h2>Connections</h2>
      <dl className="links">
        <dt>Groq</dt>
        <dd>{groq.ready ? "Connected" : groq.problem}</dd>
        <dt>Ollama</dt>
        <dd>{ollama.ready ? "Connected" : ollama.problem}</dd>
        <dt>Web search</dt>
        <dd>{setup.search === "tavily" ? "Tavily" : "DuckDuckGo, no key needed"}</dd>
      </dl>
      <details>
        <summary>Change keys</summary>
        <KeyField name="groq" label="Groq key" onSetup={onSetup} />
        <KeyField name="tavily" label="Tavily key, for search" onSetup={onSetup} />
        <p className="quiet">
          Used until you close the app. To keep a key, put it in a <code>.env</code> file.
        </p>
      </details>
    </section>
  );
}

function KeyField({ name, label, onSetup }: { name: "groq" | "tavily"; label: string; onSetup: (setup: Setup) => void }) {
  const [value, setValue] = useState("");
  const task = useTask();
  const save = () =>
    task.run(async () => {
      onSetup(await api.keys({ [name]: value }));
      setValue("");
    });
  // Not a <form>, because this also sits inside the form for the post.
  return (
    <div className="key">
      <label>
        {label}
        <input
          type="password"
          autoComplete="off"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              if (value) void save();
            }
          }}
        />
      </label>
      <button type="button" disabled={!value || task.busy} onClick={() => void save()}>
        Use it
      </button>
      <Problem>{task.error}</Problem>
    </div>
  );
}
