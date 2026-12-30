import { useState } from "react";
import type { Actions } from "./run";
import type { Mode, Run, Strategy as Plan } from "./types";
import { Arrow, Grow, Heading, IconButton, MODES, Problem, useTask } from "./ui";

const MOST = 6;

export function Strategy({ run, plan, actions }: { run: Run; plan: Plan; actions: Actions }) {
  const [mode, setMode] = useState<Mode>(plan.mode);
  const [queries, setQueries] = useState(plan.queries.length ? plan.queries : [run.brief.topic]);
  const [note, setNote] = useState("");
  const task = useTask();
  const searching = mode !== "closed_book";
  const wanted = queries.map((q) => q.trim()).filter(Boolean);

  return (
    <div className="sheet">
      <Heading turn>Check the research plan</Heading>
      <p className="lead">{plan.reason}</p>

      <fieldset className="field">
        <legend>Should it search the web?</legend>
        <div className="options">
          {(Object.keys(MODES) as Mode[]).map((key) => (
            <label key={key}>
              <input type="radio" name="mode" checked={mode === key} onChange={() => setMode(key)} />
              <span className={mode === key && key !== plan.mode ? "edited" : undefined}>
                <b>{MODES[key].name}</b>
                {key === plan.mode && <em>Suggested</em>}
                <small>{MODES[key].when}</small>
              </span>
            </label>
          ))}
        </div>
      </fieldset>

      {searching && (
        <fieldset className="field">
          <legend>What it will search for</legend>
          <ul className="queries">
            {queries.map((query, i) => (
              <li key={i}>
                <Grow
                  aria-label={`Search ${i + 1}`}
                  className={plan.queries.includes(query) ? undefined : "edited"}
                  value={query}
                  maxLength={400}
                  onChange={(e) => setQueries(queries.with(i, e.target.value.replace(/\n/g, " ")))}
                />
                <IconButton
                  icon="remove"
                  label={`Remove search ${i + 1}`}
                  disabled={queries.length === 1}
                  onClick={() => setQueries(queries.toSpliced(i, 1))}
                />
              </li>
            ))}
          </ul>
          {queries.length < MOST && (
            <button type="button" className="link" onClick={() => setQueries([...queries, ""])}>
              Add a search
            </button>
          )}
        </fieldset>
      )}

      <label className="field">
        <span>
          Anything the writer should know? <small>Optional</small>
        </span>
        <Grow
          className="edited"
          value={note}
          maxLength={2000}
          placeholder="Keep it practical, and skip the maths."
          onChange={(e) => setNote(e.target.value)}
        />
      </label>

      <Problem>{task.error}</Problem>
      <div className="actions">
        <button
          type="button"
          className="primary"
          disabled={task.busy || (searching && !wanted.length)}
          onClick={() => void task.run(() => actions.answer({ action: "approve", mode, queries: searching ? wanted : [], note }))}
        >
          {searching ? "Search, then draft an outline" : "Draft an outline"}
          <Arrow />
        </button>
        {!actions.recorded && (
          <button type="button" disabled={task.busy} onClick={() => void task.run(() => actions.answer({ action: "redo", note }))}>
            {note.trim() ? "Suggest again with this note" : "Suggest another plan"}
          </button>
        )}
      </div>
    </div>
  );
}
