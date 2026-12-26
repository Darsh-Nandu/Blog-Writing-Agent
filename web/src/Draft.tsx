import { Prose } from "./Prose";
import type { Actions } from "./run";
import type { Run } from "./types";
import { Heading, Problem, StopButton, useTask } from "./ui";

const STATE = { waiting: "Waiting", writing: "Writing", done: "Done", failed: "Failed" };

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
        <Heading>{run.outline?.title}</Heading>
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
          s.text ? (
            <div key={s.id} className={s.status === "writing" && working ? "live" : undefined}>
              <Prose text={s.text} draftFrom={run.sources} />
            </div>
          ) : (
            <h2 key={s.id} className={`to-come ${s.status}`}>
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
