import { useCallback, useEffect, useLayoutEffect, useRef, useState, type RefObject } from "react";
import { flushSync } from "react-dom";
import type { Run } from "./types";

/** Whether the person asked their system for less movement. */
export const still = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** The same curve as --glide in style.css: quick to leave, slow to land. */
const GLIDE = "cubic-bezier(0.22, 0.8, 0.2, 1)";

let current: ViewTransition | undefined;

/** Change the page, and let the browser move what is on both sides of the change. */
export function morph(update: () => void, look: "theme" | "screen" = "screen"): ViewTransition | undefined {
  if (still() || document.hidden || !("startViewTransition" in document)) {
    update();
    return undefined;
  }
  const root = document.documentElement;
  root.dataset.morph = look;
  // From far down a long page, things would have to fly in from out of sight. They rise instead.
  if (window.scrollY > 120) root.dataset.far = "";
  const change = document.startViewTransition(() => {
    delete root.dataset.far;
    flushSync(update);
  });
  current = change;
  // A change that is overtaken by the next one is skipped, and says so by failing.
  change.ready.catch(() => undefined);
  void change.finished.catch(() => undefined).finally(() => {
    if (current === change) delete root.dataset.morph;
  });
  return change;
}

export type ScreenName = "line" | "busy" | "strategy" | "outline" | "draft" | "post";

/** Which screen a run is on. */
export function screenOf(run: Run): ScreenName {
  if (run.post && run.status === "done") return "post";
  if (run.review === "strategy" && run.strategy) return "strategy";
  if (run.review === "outline" && run.outline) return "outline";
  if (run.status === "working" && run.ahead) return "line";
  if (Object.keys(run.sections).length > 0 && (run.step === "writing" || run.step === "editing")) return "draft";
  return "busy";
}

/** The run on show. Moving to another screen is a morph, and anything smaller is not. */
export function useStage(first: Run | null = null): [Run | null, (run: Run | null) => void] {
  const [run, setRun] = useState(first);
  const latest = useRef(first);
  const shown = useRef(first && screenOf(first));
  const timer = useRef(0);

  const show = useCallback((next: Run | null) => {
    latest.current = next;
    const screen = next && screenOf(next);
    const change = () => {
      window.clearTimeout(timer.current);
      timer.current = 0;
      shown.current = latest.current && screenOf(latest.current);
      morph(() => {
        // Newer than what was asked for, when more came in while the browser got ready.
        setRun(latest.current);
        window.scrollTo(0, 0);
      });
    };
    if (screen === shown.current || !shown.current || !screen) {
      window.clearTimeout(timer.current);
      timer.current = 0;
      shown.current = screen;
      setRun(next);
    } else if (screen === "busy" && shown.current === "outline") {
      // The draft follows an accepted outline at once. Wait for it, so that its titles move there.
      timer.current ||= window.setTimeout(change, 450);
    } else change();
  }, []);

  useEffect(() => () => window.clearTimeout(timer.current), []);
  return [run, show];
}

/** Text that arrives in lumps, let out evenly after its first line. It speeds up when it falls behind. */
export function useFlow(text: string, flowing: boolean): string {
  const [shown, setShown] = useState(() => (flowing && !still() ? text.indexOf("\n") + 1 : text.length));
  const target = useRef(text);
  target.current = text;
  const behind = shown < text.length;
  useEffect(() => {
    if (!behind) return;
    if (still()) return setShown(target.current.length);
    const timer = window.setInterval(() => {
      setShown((n) => Math.min(target.current.length, n + Math.max(3, Math.ceil((target.current.length - n) * 0.07))));
    }, 40);
    return () => window.clearInterval(timer);
  }, [behind]);
  // Half a citation would show its brackets for a moment.
  return behind ? text.slice(0, shown).replace(/\[[^\]\s]*$/, "") : text;
}

/** Slide the items of a list to their new places after they are reordered, added or removed. */
export function useSlide(list: RefObject<HTMLElement | null>, order: string) {
  const places = useRef(new Map<Element, number>());
  const last = useRef(order);
  // After every render, because typing changes the heights too.
  useLayoutEffect(() => {
    const items = [...(list.current?.children ?? [])] as HTMLElement[];
    const moved = last.current !== order && !still();
    const now = new Map(items.map((item) => [item as Element, item.offsetTop]));
    for (const item of moved ? items : []) {
      const by = (places.current.get(item) ?? item.offsetTop) - item.offsetTop;
      if (by) {
        // The one that travels further passes in front of the other.
        const look = { background: "var(--sheet)", zIndex: Math.round(Math.abs(by)) };
        item.animate([{ ...look, transform: `translateY(${by}px)` }, { ...look, transform: "none" }], { duration: 520, easing: GLIDE });
      } else if (!places.current.has(item)) {
        item.animate([{ opacity: 0, transform: "translateY(14px)" }, { opacity: 1, transform: "none" }], { duration: 480, easing: GLIDE });
      }
    }
    places.current = now;
    last.current = order;
  });
}

/** Bring in what is below the fold when it is reached. What is on screen already stays as it is. */
export function useReveal(box: RefObject<HTMLElement | null>, items: string, again?: unknown) {
  useEffect(() => {
    if (still()) return;
    const waiting = [...(box.current?.querySelectorAll(items) ?? [])].filter((el) => el.getBoundingClientRect().top > window.innerHeight);
    const seen = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          entry.target.classList.replace("unseen", "seen");
          seen.unobserve(entry.target);
        }
      },
      { rootMargin: "0px 0px -3% 0px" },
    );
    for (const el of waiting) {
      el.classList.add("unseen");
      seen.observe(el);
    }
    return () => {
      seen.disconnect();
      for (const el of waiting) el.classList.remove("unseen", "seen");
    };
  }, [box, items, again]);
}

/** A number that runs up to its value once. */
export function useCount(to: number): number {
  const [n, setN] = useState(() => (still() ? to : 0));
  useEffect(() => {
    if (still()) return setN(to);
    const from = performance.now();
    let frame = requestAnimationFrame(function step(now) {
      const at = Math.min(1, Math.max(0, now - from) / 1100);
      setN(Math.round(to * (1 - (1 - at) ** 4)));
      if (at < 1) frame = requestAnimationFrame(step);
    });
    return () => cancelAnimationFrame(frame);
  }, [to]);
  return n;
}
