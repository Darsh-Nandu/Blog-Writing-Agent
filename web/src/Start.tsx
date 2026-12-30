import { useEffect, useRef, useState, type CSSProperties, type FormEvent } from "react";
import { api } from "./api";
import { SAMPLES } from "./samples";
import type { Allowance, Brief, Length, Provider, ProviderId, Run, Setup } from "./types";
import { Arrow, Grow, Heading, LENGTHS, Problem, useTask } from "./ui";

const IDEAS = [
  "What is new in Python 3.15",
  "SQLite or Postgres for a small web app",
  "What changed in open-source LLMs this month",
];
const NAMES: Record<ProviderId, string> = {
  gateway: "Shared models",
  groq: "Groq", ollama: "Ollama, on this computer",
};

export function Start({ setup, onSetup, from, onStart }: {
  setup: Setup | null;
  onSetup: (setup: Setup) => void;
  from?: Brief;
  onStart: (run: Run) => void;
}) {
  const [topic, setTopic] = useState(from?.topic ?? "");
  const [audience, setAudience] = useState(from?.audience ?? "");
  const [length, setLength] = useState<Length>(from?.length ?? "standard");
  const [model, setModel] = useState(() => localStorage.getItem("model") ?? "");
  const [asked, setAsked] = useState(false);
  // The button keeps saying so until the next screen is there.
  const [started, setStarted] = useState(false);
  const form = useRef<HTMLFormElement>(null);
  const task = useTask();
  const blank = topic.trim().length < 3;

  const ready = setup?.providers.filter((p) => p.ready) ?? [];
  const guest = setup?.public ?? null;
  const choices = ready.flatMap((p) => p.models.map((m) => `${p.id}:${m}`));
  const chosen = choices.includes(model) ? model : (choices[0] ?? "");
  const shared = guest !== null && chosen.startsWith("gateway:");
  const lengths = (Object.keys(LENGTHS) as Length[]).filter((l) => !(shared && l === "long"));
  const size = lengths.includes(length) ? length : "standard";
  const spent = shared && guest.left === 0;

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (blank) {
      setAsked(true);
      form.current?.querySelector("textarea")?.focus();
      return;
    }
    void task.run(async () => {
      const at = chosen.indexOf(":");
      localStorage.setItem("model", chosen);
      const run = await api.start({
        topic,
        audience,
        length: size,
        provider: chosen.slice(0, at) as ProviderId,
        model: chosen.slice(at + 1),
      });
      setStarted(true);
      onStart(run);
    });
  };

  return (
    <>
      <form className="sheet" onSubmit={submit} ref={form} noValidate>
        <Heading>What should the post be about?</Heading>
        <Grow
          className={blank ? "topic" : "topic written"}
          aria-label="Topic"
          aria-invalid={asked && blank}
          aria-describedby="topic-problem"
          placeholder="Write a topic, a question or a working title"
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
        <p id="topic-problem" className="problem" role="alert">
          {asked && blank && (audience.trim() ? `Write the topic here first. “${audience.trim()}” is in the box for readers, below.` : "Write what the post should be about first.")}
        </p>
        {!topic && (
          <div className="ideas">
            <p>Or try one of these</p>
            {IDEAS.map((idea) => (
              <button key={idea} type="button" className="chip" onClick={() => setTopic(idea)}>
                {idea}
              </button>
            ))}
          </div>
        )}

        <label className="field">
          <span>
            Who will read it? <small>Optional</small>
          </span>
          <input
            value={audience}
            maxLength={200}
            placeholder="For example, backend developers who are new to it"
            onChange={(e) => setAudience(e.target.value)}
          />
        </label>

        <fieldset className="field">
          <legend>How long?</legend>
          <div className="segments" style={{ "--of": lengths.length, "--at": lengths.indexOf(size) } as CSSProperties}>
            <span className="thumb" aria-hidden="true" />
            {lengths.map((key) => (
              <label key={key}>
                <input type="radio" name="length" checked={size === key} onChange={() => setLength(key)} />
                <span>
                  {LENGTHS[key].name} <small>about {LENGTHS[key].words.toLocaleString("en")} words</small>
                </span>
              </label>
            ))}
          </div>
        </fieldset>

        {setup && (guest ? guest.own_key : ready.length > 0) && (
          <label className="field">
            <span>Which model writes it?</span>
            <select value={chosen} onChange={(e) => setModel(e.target.value)}>
              {ready.map((p) => (
                <optgroup key={p.id} label={NAMES[p.id]}>
                  {p.models.map((m) => (
                    <option key={m} value={`${p.id}:${m}`}>
                      {guest && p.id === "gateway" ? "The free shared model" : m}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </label>
        )}
        {guest && (spent || ready.length === 0) && <NoneLeft spent={spent} onSetup={onSetup} />}
        {setup && !guest && ready.length === 0 && <Connect providers={setup.providers} onSetup={onSetup} />}

        <Problem>{task.error}</Problem>
        <div className="actions">
          <button className="primary" disabled={!chosen || spent || task.busy}>
            {task.busy || started ? "Starting…" : "Plan the post"}
            <Arrow />
          </button>
          <p>
            You check the research and the outline before anything is written.
            {shared && !spent && ` You have ${guest.left} of ${guest.per_day} free posts left today. No key needed.`}
          </p>
        </div>
      </form>

      <aside className="margin">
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
        {guest && <Guest guest={guest} onSetup={onSetup} />}
        {setup && !guest && <KeysForm setup={setup} onSetup={onSetup} />}
      </aside>
    </>
  );
}

/** What a visitor sees when the free posts are used up or the models are down. */
function NoneLeft({ spent, onSetup }: { spent: boolean; onSetup: (setup: Setup) => void }) {
  return (
    <div className="connect" role="status">
      <h2>{spent ? "No free posts left today" : "The free models are not answering"}</h2>
      <div>
        <h3>Carry on with your own key</h3>
        <p>
          <a href="https://console.groq.com/keys" target="_blank" rel="noreferrer">Make a free Groq key</a>, then paste it here.
        </p>
        <KeyField name="groq" label="Groq key" onSetup={onSetup} />
      </div>
      <div>
        <h3>Or see how it works</h3>
        <p>
          {SAMPLES[0] && <a href={`#/sample/${SAMPLES[0].name}`}>Watch a recorded run</a>}. {spent ? "Free posts are counted over 24 hours." : "Try again later."}
        </p>
      </div>
    </div>
  );
}

function Guest({ guest, onSetup }: { guest: Allowance; onSetup: (setup: Setup) => void }) {
  const task = useTask();
  return (
    <section>
      <h2>Good to know</h2>
      <p>
        Only this browser can open your posts. They are deleted after {guest.keep_days} days, so download what you want to keep.
      </p>
      <p>
        Free AI services write them, and may learn from what you type. <b>Leave out anything private.</b>
      </p>
      {guest.own_key ? (
        <p>
          Your Groq key is in use.{" "}
          <button type="button" className="link" disabled={task.busy} onClick={() => void task.run(async () => onSetup(await api.keys({ groq: "" })))}>
            Forget it
          </button>
        </p>
      ) : (
        <details>
          <summary>Want more than {guest.per_day} posts a day?</summary>
          <p>
            Free posts need no key. With your own Groq key you can write more of them, and longer ones.
          </p>
          <KeyField name="groq" label="Groq key" onSetup={onSetup} />
          <p className="quiet">It is held in memory for your posts only, never saved, and gone when the server restarts.</p>
        </details>
      )}
      <Problem>{task.error}</Problem>
    </section>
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
