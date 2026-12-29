import { apply } from "./run";
import type { Answer, Brief, Message, Run, RunSummary, Setup } from "./types";

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  let reply: Response;
  try {
    reply = await fetch(`/api${path}`, {
      method,
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new Error("The app is not answering. Try again in a moment. If it runs on your computer, check that it is still open.");
  }
  const text = await reply.text();
  if (!reply.ok) throw new Error(problem(text) ?? `That did not work (${reply.status}).`);
  return (text ? JSON.parse(text) : undefined) as T;
}

function problem(text: string): string | undefined {
  try {
    const { detail } = JSON.parse(text) as { detail: string | { loc: string[]; msg: string }[] };
    if (typeof detail === "string") return detail;
    return detail.map((d) => `${d.loc.at(-1)}: ${d.msg}`).join(". ");
  } catch {
    return undefined;
  }
}

export const api = {
  setup: () => call<Setup>("GET", "/setup"),
  keys: (keys: { groq?: string; tavily?: string }) => call<Setup>("PUT", "/keys", keys),
  runs: () => call<RunSummary[]>("GET", "/runs"),
  start: (brief: Brief) => call<Run>("POST", "/runs", brief),
  remove: (id: string) => call<void>("DELETE", `/runs/${id}`),
  answer: (id: string, answer: Answer) => call<void>("POST", `/runs/${id}/answer`, answer),
  retry: (id: string) => call<void>("POST", `/runs/${id}/retry`),
  stop: (id: string) => call<void>("POST", `/runs/${id}/stop`),
};

/** Follow a run until the returned function is called. The browser reconnects on its own. */
export function follow(id: string, show: (run: Run) => void, lost: (gone: boolean) => void): () => void {
  let run: Run | null = null;
  const events = new EventSource(`/api/runs/${id}/events`);
  events.onmessage = (event) => {
    run = apply(run, JSON.parse(event.data as string) as Message);
    if (run) show(run);
    lost(false);
  };
  events.onerror = () => lost(true);
  return () => events.close();
}
