// The shapes the Python side sends. See src/blog_agent/schemas.py and runs.py.

export type Mode = "closed_book" | "hybrid" | "open_book";
export type Length = "short" | "standard" | "long";
export type ProviderId = "gateway" | "groq" | "ollama";

export interface Brief {
  topic: string;
  audience: string;
  length: Length;
  provider: ProviderId;
  model: string;
}

export interface Strategy {
  mode: Mode;
  reason: string;
  queries: string[];
}

export interface Source {
  id: number;
  title: string;
  url: string;
  snippet: string;
  published: string | null;
}

export interface SectionPlan {
  id: number;
  title: string;
  goal: string;
  points: string[];
  words: number;
  code: boolean;
}

export interface Outline {
  title: string;
  audience: string;
  tone: string;
  kind: string;
  sections: SectionPlan[];
}

export interface Section {
  id: number;
  title: string;
  text: string;
  status: "waiting" | "writing" | "done" | "failed";
  note: string;
}

export interface Post {
  title: string;
  markdown: string;
  words: number;
  cited: Source[];
  checks: string[];
}

export type Status = "working" | "waiting" | "done" | "stopped" | "error";
export type Step = "strategy" | "research" | "outline" | "writing" | "editing" | "done";

export interface Run {
  id: string;
  created: string;
  status: Status;
  step: Step;
  review: "strategy" | "outline" | "failed" | null;
  brief: Brief;
  strategy: Strategy | null;
  sources: Source[];
  notices: string[];
  outline: Outline | null;
  sections: Record<string, Section>;
  progress: number;
  /** Place in the line. Missing in older recordings. */
  ahead?: number;
  post: Post | null;
  error: string;
  log: { at: string; text: string }[];
}

export interface RunSummary {
  id: string;
  created: string;
  status: Status;
  title: string;
}

export interface Provider {
  id: ProviderId;
  ready: boolean;
  problem: string;
  models: string[];
}

export interface Allowance {
  left: number;
  per_day: number;
  keep_days: number;
  own_key: boolean;
}

export interface Setup {
  version: string;
  providers: Provider[];
  default: ProviderId | null;
  search: "tavily" | "duckduckgo";
  /** Set when strangers share the app. */
  public: Allowance | null;
}

export type Message =
  | { type: "view"; view: Run }
  | { type: "patch"; view: Partial<Run> }
  | { type: "text"; id: number; text: string }
  | { type: "progress"; done: number };

export interface Answer {
  action?: "approve" | "redo" | "back" | "retry" | "skip";
  mode?: Mode;
  queries?: string[];
  outline?: Outline;
  note?: string;
}
