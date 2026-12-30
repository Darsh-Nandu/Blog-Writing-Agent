import { useRef, useState } from "react";
import { useSlide } from "./motion";
import type { Actions } from "./run";
import type { Outline as Plan, Run, SectionPlan } from "./types";
import { Arrow, Grow, Heading, IconButton, Problem, Sources, useTask, words } from "./ui";

const MOST = 12;
type Row = SectionPlan & { key: number };

export function Outline({ run, plan, actions }: { run: Run; plan: Plan; actions: Actions }) {
  const [title, setTitle] = useState(plan.title);
  const [rows, setRows] = useState<Row[]>(() => plan.sections.map((s) => ({ ...s, key: s.id })));
  const [note, setNote] = useState("");
  const task = useTask();
  const list = useRef<HTMLOListElement>(null);
  useSlide(list, rows.map((r) => r.key).join());

  const change = (key: number, part: Partial<SectionPlan>) =>
    setRows(rows.map((r) => (r.key === key ? { ...r, ...part } : r)));
  const move = (from: number, to: number) => {
    const row = rows[from]!;
    setRows(rows.toSpliced(from, 1).toSpliced(to, 0, row));
  };
  const add = () =>
    setRows([...rows, { key: Math.max(0, ...rows.map((r) => r.key)) + 1, id: 0, title: "", goal: "", points: [], words: 200, code: false }]);

  const complete = title.trim() !== "" && rows.every((r) => r.title.trim() !== "");
  const outline = (): Plan => ({
    ...plan,
    title: title.trim(),
    sections: rows.map(({ key: _, ...r }) => ({
      ...r,
      title: r.title.trim(),
      points: r.points.map((p) => p.trim()).filter(Boolean),
      words: Math.min(1500, Math.max(40, r.words || 200)),
    })),
  });
  const send = (action: "approve" | "redo" | "back") => task.run(() => actions.answer({ action, outline: outline(), note }));

  return (
    <>
      <div className="sheet">
        <Heading turn>Edit the outline, then have it written</Heading>
        {run.notices.map((n) => (
          <p key={n} className="notice">
            {n}
          </p>
        ))}

        <Grow
          className={`post-title the-title${title === plan.title ? "" : " edited"}`}
          aria-label="Title of the post"
          value={title}
          maxLength={400}
          onChange={(e) => setTitle(e.target.value.replace(/\n/g, " "))}
        />

        <ol className="outline" ref={list}>
          {rows.map((row, i) => {
            const was = plan.sections.find((s) => s.id === row.key);
            const pencil = (same: boolean) => (same ? undefined : "edited");
            return (
              <li key={row.key}>
                <div className="row-head">
                  <Grow
                    aria-label={`Title of section ${i + 1}`}
                    style={{ viewTransitionName: `section-${i + 1}` }}
                    className={`section-title ${pencil(row.title === was?.title) ?? ""}`}
                    placeholder="What is this section called?"
                    value={row.title}
                    maxLength={400}
                    onChange={(e) => change(row.key, { title: e.target.value.replace(/\n/g, " ") })}
                  />
                  <span className="row-actions">
                    <IconButton icon="up" label={`Move “${row.title}” up`} disabled={i === 0} onClick={() => move(i, i - 1)} />
                    <IconButton icon="down" label={`Move “${row.title}” down`} disabled={i === rows.length - 1} onClick={() => move(i, i + 1)} />
                    <IconButton icon="remove" label={`Remove “${row.title}”`} disabled={rows.length === 1} onClick={() => setRows(rows.toSpliced(i, 1))} />
                  </span>
                </div>
                <Grow
                  aria-label={`Points in section ${i + 1}, one on each line`}
                  className={`points ${pencil(row.points.join("\n") === was?.points.join("\n")) ?? ""}`}
                  placeholder="What it covers, one point on each line"
                  value={row.points.join("\n")}
                  onChange={(e) => change(row.key, { points: e.target.value.split("\n") })}
                />
                <div className="row-facts">
                  <label className={pencil(row.words === was?.words)}>
                    About{" "}
                    <input
                      type="number"
                      min={40}
                      max={1500}
                      step={10}
                      value={row.words || ""}
                      onChange={(e) => change(row.key, { words: Number(e.target.value) })}
                    />{" "}
                    words
                  </label>
                  <label className={pencil(row.code === was?.code)}>
                    <input type="checkbox" checked={row.code} onChange={(e) => change(row.key, { code: e.target.checked })} />
                    With a code example
                  </label>
                </div>
              </li>
            );
          })}
        </ol>
        <p className="outline-foot">
          {rows.length < MOST && (
            <button type="button" className="link" onClick={add}>
              Add a section
            </button>
          )}
          <span>About {words(rows.reduce((sum, r) => sum + (r.words || 0), 0))} in all</span>
        </p>

        <label className="field">
          <span>
            Want something changed? <small>Optional</small>
          </span>
          <Grow
            className="edited"
            value={note}
            maxLength={2000}
            placeholder="Add a section on testing, and make the first one shorter."
            onChange={(e) => setNote(e.target.value)}
          />
        </label>

        <Problem>{task.error || (complete ? "" : "Every section needs a title, and so does the post.")}</Problem>
        <div className="actions">
          <button type="button" className="primary" disabled={task.busy || !complete} onClick={() => void send("approve")}>
            Write the post
            <Arrow />
          </button>
          {!actions.recorded && (
            <button type="button" disabled={task.busy || !complete || !note.trim()} onClick={() => void send("redo")}>
              Redo the outline with this note
            </button>
          )}
        </div>
      </div>

      <aside className="margin">
        <section>
          <h2>{run.sources.length ? `${run.sources.length} sources to write from` : "No sources"}</h2>
          {run.sources.length > 0 ? <Sources sources={run.sources} /> : <p>It will write from what the model knows, so check the facts yourself.</p>}
          {!actions.recorded && (
            <button type="button" className="link" disabled={task.busy || !complete} onClick={() => void send("back")}>
              Change the research
            </button>
          )}
        </section>
      </aside>
    </>
  );
}
