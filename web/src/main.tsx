import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./style.css";

const boot = JSON.parse(document.getElementById("boot")?.textContent ?? "null") as { mode?: string } | null;

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App demo={boot?.mode === "demo"} />
  </StrictMode>,
);
