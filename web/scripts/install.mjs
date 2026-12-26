// Put the built page where the Python package serves it from.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";

const html = readFileSync("dist/index.html", "utf8");
if (!html.includes('<script id="boot" type="application/json">null</script>')) {
  throw new Error("The boot slot is missing from the built page.");
}
mkdirSync("../src/blog_agent/web", { recursive: true });
writeFileSync("../src/blog_agent/web/app.html", html);
console.log(`src/blog_agent/web/app.html  ${Math.round(html.length / 1024)} kB`);
