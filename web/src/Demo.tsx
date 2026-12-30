import { LIVE, REPO } from "./App";
import { Story } from "./Story";
import { SAMPLES } from "./samples";
import { Heading } from "./ui";

/** The first page of the online demo, where there is no server and so no model. */
export function Demo() {
  return (
    <>
      <div className="bench first">
        <div className="sheet">
          <Heading>It plans the post, you edit the plan, then it writes</Heading>
          <p className="lead">
            Watch a recorded run. It stops where the real one stops: before it searches the web, and before it writes.
          </p>
          <ul className="recordings">
            {SAMPLES.map((s) => (
              <li key={s.name}>
                <a href={`#/sample/${s.name}`}>{s.topic}</a>
                <p>{s.about}</p>
              </li>
            ))}
          </ul>
        </div>
        <aside className="margin">
          <section>
            <h2>Write your own</h2>
            <p>
              <a href={LIVE}>Use the live app</a>, with no account and no key.
            </p>
            <p>
              Or run it on your computer, with a local model or a Groq key. You need <a href="https://docs.astral.sh/uv/">uv</a>.
            </p>
            <pre tabIndex={0}>uvx --from git+{REPO} blog-agent</pre>
            <p>
              <a href={REPO}>Code and instructions on GitHub</a>
            </p>
          </section>
        </aside>
      </div>
      <Story />
    </>
  );
}
