import { memo } from "react";
import Markdown, { type Components } from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import remarkGfm from "remark-gfm";
import type { Source } from "./types";

const published: Components = {
  a: ({ href, children }) => {
    const cite = typeof children === "string" && /^\[\d+\]$/.test(children);
    return (
      <a href={href} target="_blank" rel="noreferrer" className={cite ? "cite" : undefined}>
        {cite ? children.slice(1, -1) : children}
      </a>
    );
  },
  pre: ({ children }) => <pre tabIndex={0}>{children}</pre>,
};

// A draft can hold links the model made up. They are removed at the end, so do not offer them here.
const draft: Components = {
  ...published,
  a: ({ href, children }) => {
    const cite = typeof children === "string" && /^\[\d+\]$/.test(children);
    return cite ? (
      <a href={href} target="_blank" rel="noreferrer" className="cite">
        {children.slice(1, -1)}
      </a>
    ) : (
      <>{children}</>
    );
  },
};

/** Markdown as it will look when published. HTML in the text is shown as text, never run. */
export const Prose = memo(function Prose({ text, draftFrom }: { text: string; draftFrom?: Source[] }) {
  // Drafts still cite by label. The finished post has real links.
  const ready = text.replace(/\[S(\d+)\]/g, (label, id: string) => {
    const source = draftFrom?.find((s) => s.id === Number(id));
    return source ? `[\\[${id}\\]](<${source.url}>)` : label;
  });
  return (
    <div className="prose">
      <Markdown remarkPlugins={[remarkGfm]} rehypePlugins={[[rehypeHighlight, { detect: false }]]} components={draftFrom ? draft : published}>
        {ready}
      </Markdown>
    </div>
  );
});
