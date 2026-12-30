import { useRef, useState } from "react";
import { useCount, useReveal } from "./motion";
import { Prose } from "./Prose";
import type { Post, Run } from "./types";
import { Heading, Sources, words, writer } from "./ui";

export function Finished({ run, post }: { run: Run; post: Post }) {
  const [raw, setRaw] = useState(false);
  const page = useRef<HTMLElement>(null);
  const count = useCount(post.words);
  useReveal(page, ".prose > *", raw);
  const [copied, setCopied] = useState<"" | "yes" | "no">("");
  // The title is this screen's heading, and the sources are in the margin.
  const body = post.markdown.replace(/^# .*\n+/, "").replace(/\n+## Sources\n[\s\S]*$/, "\n");

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(post.markdown);
      setCopied("yes");
    } catch {
      setRaw(true);
      setCopied("no");
    }
    window.setTimeout(() => setCopied(""), 3000);
  };
  const save = () => {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([post.markdown], { type: "text/markdown" }));
    link.download = `${post.title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 60) || "post"}.md`;
    link.click();
    URL.revokeObjectURL(link.href);
  };

  return (
    <>
      <article className="sheet" ref={page}>
        {raw ? (
          <pre className="raw" tabIndex={0}>
            {post.markdown}
          </pre>
        ) : (
          <>
            <Heading title>{post.title}</Heading>
            <Prose text={body} />
          </>
        )}
      </article>

      <aside className="margin">
        <section>
          <h2 className="count">{words(count)}</h2>
          <p>
            {Math.max(1, Math.round(post.words / 230))} min read, written with {writer(run.brief)}
          </p>
          <div className="stack">
            <button type="button" className="primary" onClick={() => void copy()}>
              {copied === "yes" && (
                <svg className="copied" viewBox="0 0 16 16" width="15" height="15" aria-hidden="true">
                  <path d="M3 8.6l3.2 3.2L13 5" pathLength="1" />
                </svg>
              )}
              {copied === "yes" ? "Copied" : copied === "no" ? "Select the text to copy it" : "Copy Markdown"}
            </button>
            <button type="button" onClick={save}>
              Download .md
            </button>
            <button type="button" aria-pressed={raw} onClick={() => setRaw(!raw)}>
              {raw ? "Show the post" : "Show the Markdown"}
            </button>
          </div>
        </section>
        {post.checks.length > 0 && (
          <section className="checks">
            <h2>
              <mark>Check before publishing</mark>
            </h2>
            <ul>
              {post.checks.map((c) => (
                <li key={c}>{c}</li>
              ))}
            </ul>
          </section>
        )}
        {post.cited.length > 0 && (
          <section>
            <h2>Sources</h2>
            <p className="quiet">These pages are real, but the model can misreport them. Open the ones that matter.</p>
            <Sources sources={post.cited} numbered />
          </section>
        )}
      </aside>
    </>
  );
}
