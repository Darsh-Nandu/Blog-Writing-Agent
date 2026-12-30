import { useEffect, useMemo, useRef, useState } from "react";
import { apply } from "./run";
import { SAMPLES } from "./samples";
import type { Run } from "./types";
import { site } from "./ui";

const STEPS = [
  { title: "It plans the research.", text: "It decides whether to search, and for what. You check the searches before it looks anything up." },
  { title: "You shape the outline.", text: "Rewrite a title, move a section, change its length. It writes from what you leave." },
  { title: "Every section at once.", text: "Each one has its own writer, working from the pages it read. Then the whole post is copy-edited." },
  { title: "Every source is numbered.", text: "A link the search did not find is taken out, and you are told what to check before you publish." },
];

/** What a run does, told while scrolling. The sheet shows a real recorded run. */
export function Story() {
  const [at, setAt] = useState(0);
  const steps = useRef<HTMLOListElement>(null);
  const run = useMemo(() => SAMPLES[0]?.events.reduce<Run | null>((now, [, message]) => apply(now, message), null), []);

  useEffect(() => {
    const middle = new IntersectionObserver(
      (entries) => {
        for (const e of entries) if (e.isIntersecting) setAt([...steps.current!.children].indexOf(e.target));
      },
      // A thin band: whichever step crosses it is the one on show. On a phone the sheet covers the middle.
      { rootMargin: window.innerWidth > 860 ? "-50% 0px -48% 0px" : "-76% 0px -22% 0px" },
    );
    for (const step of steps.current!.children) middle.observe(step);
    return () => middle.disconnect();
  }, []);

  if (!run?.outline || !run.strategy) return null;
  const { strategy, outline, sources } = run;
  return (
    <section className="story" aria-labelledby="story">
      <h2 id="story">
        <span>It plans.</span> <span>You edit.</span> <span>Then it writes.</span>
      </h2>
      <div className="story-body">
        <ol className="story-steps" ref={steps}>
          {STEPS.map((s, i) => (
            <li key={s.title} className={i === at ? "on" : undefined}>
              <h3>{s.title}</h3>
              <p>{s.text}</p>
            </li>
          ))}
        </ol>
        <div className="story-stage">
          <div className={`paper at-${at}`} aria-hidden="true">
            <p className="paper-title">
              <span>{run.brief.topic}</span>
              <span>{outline.title}</span>
            </p>
            <ul className="paper-searches">
              {strategy.queries.map((q) => (
                <li key={q}>
                  <svg viewBox="0 0 16 16" width="15" height="15">
                    <circle cx="7" cy="7" r="4.6" />
                    <path d="M10.5 10.5L14 14" />
                  </svg>
                  {q}
                </li>
              ))}
            </ul>
            <ol className="paper-sections">
              {outline.sections.slice(0, 4).map((s) => (
                <li key={s.id}>
                  <b>{s.title}</b>
                  <small>{s.words} words</small>
                  <i />
                  <i />
                  <i />
                </li>
              ))}
            </ol>
            <ul className="paper-sources">
              {sources.slice(0, 3).map((s) => (
                <li key={s.id}>
                  <b>{s.id}</b> {site(s.url)}
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </section>
  );
}
