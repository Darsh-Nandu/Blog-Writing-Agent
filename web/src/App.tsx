import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type MouseEvent } from "react";
import { api, follow } from "./api";
import { Demo } from "./Demo";
import { morph, useStage } from "./motion";
import { Player, type Actions } from "./run";
import { RunScreen } from "./RunScreen";
import { SAMPLES, type Sample } from "./samples";
import { Start } from "./Start";
import { Story } from "./Story";
import type { Brief, Run, RunSummary, Setup } from "./types";
import { day, IconButton } from "./ui";

export const LIVE = "https://blog-agent-152-70-79-92.sslip.io";
export const REPO = "https://github.com/Darsh-Nandu/Blog-Writing-Agent";

export function App({ demo }: { demo: boolean }) {
  const path = usePath();
  const [setup, setSetup] = useState<Setup | null>(null);
  const [offline, setOffline] = useState("");
  const [again, setAgain] = useState<Brief>();
  // The run that was just started, so that its screen is there before the server is asked again.
  const [begun, setBegun] = useState<Run>();
  const [, kind, name] = path.split("/");

  const first = kind !== "run" && kind !== "sample";
  useEffect(() => {
    // Again on every visit to the first page, because the free posts left can change.
    if (!demo) api.setup().then(setSetup, (e: Error) => setOffline(e.message));
  }, [demo, first]);
  // Before the page is shown, so that a morph ends at the top.
  useLayoutEffect(() => {
    // In braces: newer browsers return a promise here, which React would take for a clean-up.
    void window.scrollTo(0, 0);
  }, [path]);

  const go = (to: string) => (location.hash = to);
  const restart = (brief?: Brief) => {
    setAgain(brief);
    go("/");
  };
  const sample = kind === "sample" ? SAMPLES.find((s) => s.name === name) : undefined;

  return (
    <>
      <header>
        <a className="wordmark" href="#/" onClick={() => setAgain(undefined)}>
          <svg viewBox="0 0 24 24" width="24" height="24" aria-hidden="true">
            <rect x="3" y="1" width="18" height="22" rx="1" className="page" />
            <path d="M7 7h10" className="marker" />
            <path d="M7 13h10M7 18h6" className="pencil" />
          </svg>
          <span>Blog Writing Agent</span>
        </a>
        <nav>
          {!demo && <Past path={path} />}
          {(demo || setup?.public) && <a href={REPO}>GitHub</a>}
          {!demo && path !== "/" && path !== "" && <a href="#/" onClick={() => setAgain(undefined)}>New post</a>}
          <Theme />
        </nav>
      </header>
      <main>
        {offline && <p className="halt" role="alert">{offline}</p>}
        {sample ? (
          <Recorded key={sample.name} sample={sample} />
        ) : kind === "run" && name && !demo ? (
          <Live key={name} id={name} begun={begun?.id === name ? begun : undefined} onAgain={restart} />
        ) : demo ? (
          <Demo />
        ) : (
          <>
            <div className="bench first">
              <Start
                key={again?.topic}
                setup={setup}
                onSetup={setSetup}
                from={again}
                onStart={(run) => {
                  setBegun(run);
                  go(`/run/${run.id}`);
                }}
              />
            </div>
            <Story />
          </>
        )}
      </main>
    </>
  );
}

function Live({ id, begun, onAgain }: { id: string; begun?: Run; onAgain: (brief: Brief) => void }) {
  const [run, show] = useStage(begun);
  const [lost, setLost] = useState(false);
  const [problem, setProblem] = useState("");
  useEffect(() => follow(id, show, setLost), [id, show]);
  const actions = useMemo<Actions>(
    () => ({
      recorded: false,
      answer: (answer) => api.answer(id, answer),
      stop: () => void api.stop(id),
      retry: () => {
        setProblem("");
        api.retry(id).catch((e: Error) => setProblem(e.message));
      },
    }),
    [id],
  );
  if (!run) return <p className="halt">{lost ? "There is no such post, or the app has been closed." : "Opening…"}</p>;
  return (
    <>
      {lost && <p className="halt" role="alert">The app is not answering. This page picks up again when it does.</p>}
      {problem && <p className="halt" role="alert">{problem}</p>}
      <RunScreen run={run} actions={actions} onAgain={() => onAgain(run.brief)} />
    </>
  );
}

function Recorded({ sample }: { sample: Sample }) {
  const [run, show] = useStage();
  const [round, setRound] = useState(0);
  const player = useRef<Player>(null);
  useEffect(() => {
    const p = new Player(sample.events, show);
    player.current = p;
    p.play();
    return p.pause;
  }, [sample, round, show]);
  const actions = useMemo<Actions>(
    () => ({
      recorded: true,
      answer: async () => player.current?.play(),
      stop: () => undefined,
      retry: () => undefined,
    }),
    [],
  );
  if (!run) return null;
  return (
    <>
      <div className="tape">
        <p>
          <b>Recorded run.</b> {sample.recorded} Your edits here change nothing.
        </p>
        {run.status === "done" ? (
          <button type="button" className="link" onClick={() => setRound(round + 1)}>
            Play it again
          </button>
        ) : (
          <button type="button" className="link" onClick={() => player.current?.skip()}>
            Skip to the finished post
          </button>
        )}
      </div>
      <RunScreen run={run} actions={actions} onAgain={() => setRound(round + 1)} />
    </>
  );
}

const STATUS = { working: "Working", waiting: "Your turn", done: "", stopped: "Stopped", error: "Stopped by an error" };

function Past({ path }: { path: string }) {
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const load = useCallback(() => void api.runs().then(setRuns, () => undefined), []);
  useEffect(load, [load, path, open]);
  useEffect(() => setOpen(false), [path]);
  useEffect(() => {
    if (!open) return;
    const close = (e: Event) => {
      if (e instanceof KeyboardEvent ? e.key === "Escape" : !box.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("keydown", close);
    };
  }, [open]);
  if (!runs.length) return null;

  const remove = async (run: RunSummary) => {
    if (!window.confirm(`Delete “${run.title}”? This cannot be undone.`)) return;
    await api.remove(run.id);
    if (path === `/run/${run.id}`) location.hash = "/";
    load();
  };
  return (
    <div className="past" ref={box}>
      <button type="button" className="link" aria-expanded={open} onClick={() => setOpen(!open)}>
        Your posts
      </button>
      {open && (
        <ul>
          {runs.map((r) => (
            <li key={r.id}>
              <a href={`#/run/${r.id}`} aria-current={path === `/run/${r.id}` ? "page" : undefined}>
                <span>{r.title}</span>
                <small>
                  {day(r.created)}
                  {STATUS[r.status] && ", "}
                  {r.status === "waiting" ? <mark>{STATUS.waiting}</mark> : STATUS[r.status]}
                </small>
              </a>
              <IconButton icon="remove" label={`Delete “${r.title}”`} onClick={() => void remove(r)} />
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function Theme() {
  const system = () => (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme ?? system());
  const flip = (event: MouseEvent) => {
    const next = theme === "dark" ? "light" : "dark";
    const { left, top, width, height } = event.currentTarget.getBoundingClientRect();
    const [x, y] = [left + width / 2, top + height / 2];
    const change = morph(() => {
      document.documentElement.dataset.theme = next;
      localStorage.setItem("theme", next);
      setTheme(next);
    }, "theme");
    // The new theme spreads out from the button.
    void change?.ready.then(() => {
      const far = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
      document.documentElement.animate(
        { clipPath: [`circle(0 at ${x}px ${y}px)`, `circle(${far}px at ${x}px ${y}px)`] },
        { duration: 620, easing: "cubic-bezier(0.4, 0, 0.2, 1)", pseudoElement: "::view-transition-new(root)" },
      );
    }, () => undefined);
  };
  return (
    <button type="button" className="link" aria-label={`Use the ${theme === "dark" ? "light" : "dark"} theme`} onClick={flip}>
      {theme === "dark" ? "Light" : "Dark"}
    </button>
  );
}

function usePath() {
  const [path, setPath] = useState(() => location.hash.slice(1));
  useEffect(() => {
    const read = () => void morph(() => setPath(location.hash.slice(1)));
    window.addEventListener("hashchange", read);
    return () => window.removeEventListener("hashchange", read);
  }, []);
  return path;
}
