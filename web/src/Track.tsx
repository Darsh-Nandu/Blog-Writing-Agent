import type { CSSProperties } from "react";
import type { Run, Step } from "./types";

const STEPS: { name: string; steps: Step[] }[] = [
  { name: "Research", steps: ["strategy", "research"] },
  { name: "Outline", steps: ["outline"] },
  { name: "Writing", steps: ["writing", "editing"] },
  { name: "Post", steps: ["done"] },
];

/** Where the run is. The light part slides to the step, and turns yellow when it waits for the person. */
export function Track({ run }: { run: Run }) {
  const step = run.review === "strategy" ? "strategy" : run.review === "outline" ? "outline" : run.step;
  const at = STEPS.findIndex((s) => s.steps.includes(step));
  const turn = run.status === "waiting";
  const working = run.status === "working";
  const done = run.status === "done";

  // Only writing knows how far it is. The copy edit is the last fifth of it.
  const sections = Object.values(run.sections);
  const written = sections.filter((s) => s.status === "done").length / Math.max(1, sections.length);
  const filled = step === "writing" ? written * 0.8 : step === "editing" ? 0.8 + run.progress * 0.2 : 0;

  return (
    <div className="track" style={{ "--at": at, "--filled": filled } as CSSProperties}>
      <span className={`thumb${turn ? " turn" : ""}${working ? " working" : ""}`} aria-hidden="true" />
      <ol aria-label="Progress">
        {STEPS.map((s, i) => {
          const past = i < at || done;
          return (
            <li key={s.name} className={past ? "past" : i === at ? (turn ? "now turn" : "now") : undefined} aria-current={i === at ? "step" : undefined}>
              <svg viewBox="0 0 20 20" width="18" height="18" aria-hidden="true" className={i === at && working ? "spin" : undefined}>
                <circle className="ring" cx="10" cy="10" r="8" pathLength="1" />
                {i === at && working && <circle className="arc" cx="10" cy="10" r="8" pathLength="1" />}
                <circle className="disc" cx="10" cy="10" r="9" />
                <path className="tick" d="M6 10.4l2.7 2.7L14 7.6" pathLength="1" />
              </svg>
              <span>{s.name}</span>
              {i === at && turn && <em>Your turn</em>}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
