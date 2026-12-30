import { useEffect, useLayoutEffect, useRef, useState, type ReactNode, type TextareaHTMLAttributes } from "react";
import type { Brief, Length, Mode, Source } from "./types";

export const LENGTHS: Record<Length, { name: string; words: number }> = {
  short: { name: "Short", words: 700 },
  standard: { name: "Standard", words: 1400 },
  long: { name: "Long", words: 2600 },
};

export const MODES: Record<Mode, { name: string; when: string }> = {
  closed_book: { name: "No search", when: "For settled topics. It writes from memory, so small models make more mistakes." },
  hybrid: { name: "Search the last year", when: "For topics where versions, names and examples keep changing." },
  open_book: { name: "Search the last week", when: "For news. If the week was quiet, it looks back a month." },
};

/** What wrote a post. On the shared models a backup may have stepped in. */
export const writer = (brief: Brief) => (brief.provider === "gateway" ? `${brief.model} or a backup model` : brief.model);

export const words = (n: number) => `${n.toLocaleString("en")} ${n === 1 ? "word" : "words"}`;
export const day = (iso: string) =>
  new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
export const site = (url: string) => {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
};

/** A text field that is as tall as what is in it. */
export function Grow({ value, ...rest }: TextareaHTMLAttributes<HTMLTextAreaElement> & { value: string }) {
  const field = useRef<HTMLTextAreaElement>(null);
  useLayoutEffect(() => {
    const fit = () => {
      const el = field.current;
      if (!el) return;
      el.style.height = "0";
      el.style.height = `${el.scrollHeight + el.offsetHeight - el.clientHeight}px`;
    };
    fit();
    void document.fonts?.ready.then(fit);
    window.addEventListener("resize", fit);
    return () => window.removeEventListener("resize", fit);
  }, [value]);
  return <textarea ref={field} rows={1} value={value} {...rest} />;
}

/** The heading of a screen. `turn` marks it as waiting for the person, `title` as the title of the post. */
export function Heading({ children, turn, title }: { children: ReactNode; turn?: boolean; title?: boolean }) {
  const ref = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    ref.current?.focus({ preventScroll: true });
  }, []);
  return (
    <h1 ref={ref} tabIndex={-1} className={title ? "the-title" : undefined}>
      {turn ? <mark>{children}</mark> : children}
    </h1>
  );
}

export function Sources({ sources, numbered }: { sources: Source[]; numbered?: boolean }) {
  const List = numbered ? "ol" : "ul";
  return (
    <List className="sources">
      {sources.map((s) => (
        <li key={s.id}>
          <a href={s.url} target="_blank" rel="noreferrer">
            {s.title}
          </a>
          <small>
            {site(s.url)}, {s.published ? day(s.published) : "no date"}
          </small>
        </li>
      ))}
    </List>
  );
}

/** Runs something that can fail, and keeps what to show while it does. */
export function useTask() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const run = async (work: () => Promise<unknown>) => {
    setBusy(true);
    setError("");
    try {
      await work();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  return { busy, error, run };
}

export const Problem = ({ children }: { children: ReactNode }) =>
  children ? (
    <p className="problem" role="alert">
      {children}
    </p>
  ) : null;

const PATHS = {
  up: "M8 13V3M4 7l4-4 4 4",
  down: "M8 3v10M4 9l4 4 4-4",
  remove: "M4 4l8 8M12 4l-8 8",
};

export function IconButton({ icon, label, ...rest }: { icon: keyof typeof PATHS; label: string; disabled?: boolean; onClick: () => void }) {
  return (
    <button type="button" className="icon" aria-label={label} title={label} {...rest}>
      <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
        <path d={PATHS[icon]} fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
      </svg>
    </button>
  );
}

/** Points at what comes next, and leans that way under the pointer. */
export const Arrow = () => (
  <svg className="arrow" viewBox="0 0 16 16" width="15" height="15" aria-hidden="true">
    <path d="M2.5 8h10M8.5 4l4 4-4 4" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

/** The sheet from the logo, being written on. */
export const Scribe = () => (
  <svg className="scribe" viewBox="0 0 48 56" width="48" height="56" aria-hidden="true">
    <rect x="1" y="1" width="46" height="54" rx="6" />
    <path className="yellow" d="M10 15h28" pathLength="1" />
    <path d="M10 28h28" pathLength="1" />
    <path d="M10 36h28" pathLength="1" />
    <path d="M10 44h16" pathLength="1" />
  </svg>
);

/** The model may need a moment to finish its sentence, so say that the click was seen. */
export function StopButton({ onStop }: { onStop: () => void }) {
  const [stopping, setStopping] = useState(false);
  return (
    <button
      type="button"
      disabled={stopping}
      onClick={() => {
        setStopping(true);
        onStop();
      }}
    >
      {stopping ? "Stopping" : "Stop"}
    </button>
  );
}
