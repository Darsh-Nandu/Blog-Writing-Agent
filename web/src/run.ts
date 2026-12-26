import type { Answer, Message, Run } from "./types";

/** What a screen can do to the run it shows. A recording can only play on. */
export interface Actions {
  recorded: boolean;
  answer: (answer: Answer) => Promise<void>;
  stop: () => void;
  retry: () => void;
}

export function apply(run: Run | null, message: Message): Run | null {
  if (message.type === "view") return message.view;
  if (!run) return run;
  switch (message.type) {
    case "patch":
      return { ...run, ...message.view };
    case "progress":
      return { ...run, progress: message.done };
    case "text": {
      const section = run.sections[message.id];
      if (!section) return run;
      const next = { ...section, text: section.text + message.text };
      return { ...run, sections: { ...run.sections, [message.id]: next } };
    }
  }
}

export type Recording = [at: number, message: Message][];

// The longest a stretch of a recording may take to play, in seconds.
const LONGEST: Record<string, number> = { strategy: 2, research: 3.5, outline: 2.5, writing: 16, editing: 4 };

/** Plays a recorded run, faster than it happened, and waits wherever the real one waited. */
export class Player {
  private at = 0;
  private run: Run | null = null;
  private timer = 0;
  private readonly delays: number[];

  constructor(
    private readonly events: Recording,
    private readonly show: (run: Run | null) => void,
  ) {
    this.delays = paced(events);
  }

  /** Play up to the next stop. */
  play = () => {
    window.clearTimeout(this.timer);
    this.step();
  };

  /** Jump to the end. */
  skip = () => {
    window.clearTimeout(this.timer);
    while (this.at < this.events.length) this.next();
    this.show(this.run);
  };

  pause = () => window.clearTimeout(this.timer);

  private next() {
    const event = this.events[this.at++];
    if (event) this.run = apply(this.run, event[1]);
  }

  private step = () => {
    this.next();
    this.show(this.run);
    if (this.at >= this.events.length || this.run?.status === "waiting") return;
    this.timer = window.setTimeout(this.step, this.delays[this.at]);
  };
}

/** How long to wait before each event, in milliseconds. */
function paced(events: Recording): number[] {
  const steps: string[] = [];
  let run: Run | null = null;
  for (const [, message] of events) {
    run = apply(run, message);
    steps.push(run?.step ?? "strategy");
  }
  const gaps = events.map(([at], i) => (i ? at - events[i - 1]![0] : 0));
  const total: Record<string, number> = {};
  gaps.forEach((gap, i) => (total[steps[i - 1] ?? "strategy"] = (total[steps[i - 1] ?? "strategy"] ?? 0) + gap));
  return gaps.map((gap, i) => {
    const step = steps[i - 1] ?? "strategy";
    return gap * Math.min(1, (LONGEST[step] ?? 2) / (total[step] || 1)) * 1000;
  });
}
