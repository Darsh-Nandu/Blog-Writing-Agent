import type { Recording } from "../run";
import python from "./python-3-15.json";

export interface Sample {
  name: string;
  topic: string;
  about: string;
  /** Said above the recording while it plays. */
  recorded: string;
  events: Recording;
}

// Recorded with scripts/record_sample.py. Nothing in them was edited.
export const SAMPLES: Sample[] = [
  {
    name: "python-3-15",
    topic: "What is new in Python 3.15",
    about: "Newer than the model, so it searches and reads first. It suggested last week's news, and the person chose the last year instead. Not all of it is right: the example of new comprehension syntax is old syntax.",
    recorded: "Made with qwen3.5:4b, a small model, on a laptop without a graphics card. It took 11 minutes and plays in under one.",
    events: python as unknown as Recording,
  },
];
