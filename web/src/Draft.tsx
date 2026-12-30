import { Prose } from "./Prose";
import type { Actions } from "./run";
import { useFlow } from "./motion";
import type { Run, Section, Source } from "./types";
import { Heading, Problem, StopButton, useTask } from "./ui";

const STATE = { waiting: "Waiting", writing: "Writing", done: "Done", failed: "Failed" };

/** Its title is written, or it has none to wait for. Until then the title from the outline stays. */
const titled = (s: Section) => s.text.includes("\n") || (s.text !== "" && s.status === "done");

function Part({ section, live, sources }: { section: Section; live: boolean; sources: Source[] }) {
  const text = useFlow(section.text, live);
  return (
    <div className={live || text.length < section.text.length ? "part live" : "part"}>
      <Prose text={text} draftFrom={sources} />
    </div>
  );
}

/** The post while it is being written: every section fills in at the same time. */
export function Draft({ run, actions }: { run: Run; actions: Actions }) {
  const task = useTask();
  const sections = Object.values(run.sections);
  const done = sections.filter((s) => s.status === "done").length;
  const failed = sections.filter((s) => s.status === "failed");
  const editing = run.step === "editing";
  const working = run.status === "working";
  const progress = editing ? run.progress : done / Math.max(1, sections.length);

  return (
    <>
      <article className="sheet">
        <Heading title>{run.outline?.title}</Heading>
        {run.review === "failed" && (
          <div className="notice">
            <p>
              <b>{failed.length === 1 ? "One section could not be written." : `${failed.length} sections could not be written.`}</b>{" "}
              {failed[0]?.note}
            </p>
            <div className="actions">
              <button type="button" className="primary" disabled={task.busy} onClick={() => void task.run(() => actions.answer({ action: "retry" }))}>
                Try again
              </button>
              {done > 0 && (
                <button type="button" disabled={task.busy} onClick={() => void task.run(() => actions.answer({ action: "skip" }))}>
                  Go on without {failed.length === 1 ? "it" : "them"}
                </button>
              )}
            </div>
            <Problem>{task.error}</Problem>
          </div>
        )}
        {sections.map((s) =>
          titled(s) ? (
            <Part key={s.id} section={s} live={s.status === "writing" && working} sources={run.sources} />
          ) : (
            <h2 key={s.id} className={`to-come ${s.status}`} style={{ viewTransitionName: `section-${s.id}` }}>
              {s.title}
            </h2>
          ),
        )}
      </article>

      <aside className="margin early">
        <section>
          <h2>{editing ? "Copy-editing" : `${done} of ${sections.length} sections written`}</h2>
          <progress value={progress} aria-label={editing ? "Copy-edit" : "Sections written"} />
          {editing ? (
            <p>Removing repetition and smoothing the joins. Titles, code and sources are not allowed to change.</p>
          ) : (
            <ol className="states">
              {sections.map((s) => (
                <li key={s.id} className={s.status}>
                  {s.title}
                  <small>{STATE[s.status]}</small>
                </li>
              ))}
            </ol>
          )}
          {working && !actions.recorded && <StopButton onStop={actions.stop} />}
        </section>
      </aside>
    </>
  );
}
