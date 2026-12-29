import { useEffect } from "react";
import { Draft } from "./Draft";
import { Finished } from "./Finished";
import { Outline } from "./Outline";
import type { Actions } from "./run";
import { Strategy } from "./Strategy";
import type { Run, Step } from "./types";
import { Heading, LENGTHS, StopButton, writer } from "./ui";

const STEPS: { name: string; steps: Step[] }[] = [
  { name: "Research", steps: ["strategy", "research"] },
  { name: "Outline", steps: ["outline"] },
  { name: "Writing", steps: ["writing", "editing"] },
  { name: "Post", steps: ["done"] },
];
const BUSY: Partial<Record<Step, string>> = {
  strategy: "Thinking about the topic",
  research: "Searching the web",
  outline: "Drafting the outline",
};

export function RunScreen({ run, actions, onAgain }: { run: Run; actions: Actions; onAgain: () => void }) {
  const step = run.review === "strategy" ? "strategy" : run.review === "outline" ? "outline" : run.step;
  const turn = run.status === "waiting";
  useEffect(() => {
    const what = turn ? "Your turn" : run.status === "done" ? "Done" : run.status === "working" ? "Working" : "Stopped";
    document.title = `${what} · ${run.outline?.title ?? run.brief.topic}`;
    return () => {
      document.title = "Blog Writing Agent";
    };
  }, [turn, run.status, run.outline?.title, run.brief.topic]);

  return (
    <>
      <Track step={step} turn={turn} />
      <div className="bench">
        {(run.status === "error" || run.status === "stopped") && (
          <div className="halt" role="alert">
            <p>{run.status === "stopped" ? "This run was stopped. Everything finished so far is kept." : run.error}</p>
            <button type="button" className="primary" onClick={actions.retry}>
              {run.status === "stopped" ? "Carry on" : "Try again"}
            </button>
            <button type="button" onClick={onAgain}>
              Start over
            </button>
          </div>
        )}
        <Screen run={run} actions={actions} onAgain={onAgain} />
      </div>
      <p className="sr" role="status">
        {turn ? "It is your turn." : run.status === "done" ? "The post is finished." : run.log.at(-1)?.text}
      </p>
    </>
  );
}

function Screen({ run, actions, onAgain }: { run: Run; actions: Actions; onAgain: () => void }) {
  if (run.post && run.status === "done") return <Finished run={run} post={run.post} />;
  if (run.review === "strategy" && run.strategy) {
    return (
      <>
        <Strategy key={run.log.length} run={run} plan={run.strategy} actions={actions} />
        <aside className="margin">
          <TheBrief run={run} onAgain={actions.recorded ? undefined : onAgain} />
        </aside>
      </>
    );
  }
  if (run.review === "outline" && run.outline) {
    return <Outline key={run.log.length} run={run} plan={run.outline} actions={actions} />;
  }
  if (run.status === "working" && run.ahead) {
    return (
      <>
        <div className="sheet busy">
          <Heading>Waiting for a free place</Heading>
          <p role="status">
            {run.ahead === 1 ? "You are next." : `You are number ${run.ahead} in line.`} It starts by itself, and you can close this page
            and come back.
          </p>
          <StopButton onStop={actions.stop} />
        </div>
        <aside className="margin">
          <TheBrief run={run} />
        </aside>
      </>
    );
  }
  if (Object.keys(run.sections).length > 0 && (run.step === "writing" || run.step === "editing")) {
    return <Draft run={run} actions={actions} />;
  }
  return (
    <>
      <div className="sheet busy">
        <Heading>{BUSY[run.step] ?? "Working"}</Heading>
        <ol className="log">
          {run.log.map((line, i) => (
            <li key={i}>{line.text}</li>
          ))}
        </ol>
        {run.status === "working" && !actions.recorded && <StopButton onStop={actions.stop} />}
      </div>
      <aside className="margin">
        <TheBrief run={run} />
      </aside>
    </>
  );
}

function TheBrief({ run, onAgain }: { run: Run; onAgain?: () => void }) {
  return (
    <section>
      <h2>You asked for</h2>
      <p className="asked">{run.brief.topic}</p>
      <dl className="links">
        {run.brief.audience && (
          <>
            <dt>For</dt>
            <dd>{run.brief.audience}</dd>
          </>
        )}
        <dt>Length</dt>
        <dd>about {LENGTHS[run.brief.length].words.toLocaleString("en")} words</dd>
        <dt>Model</dt>
        <dd>{writer(run.brief)}</dd>
      </dl>
      {onAgain && (
        <button type="button" className="link" onClick={onAgain}>
          Change this
        </button>
      )}
    </section>
  );
}

function Track({ step, turn }: { step: Step; turn: boolean }) {
  const at = STEPS.findIndex((s) => s.steps.includes(step));
  return (
    <ol className="track" aria-label="Progress">
      {STEPS.map((s, i) => (
        <li key={s.name} className={i < at ? "past" : i === at ? "now" : undefined} aria-current={i === at ? "step" : undefined}>
          {i === at && turn ? <mark>{s.name}: your turn</mark> : s.name}
        </li>
      ))}
    </ol>
  );
}
