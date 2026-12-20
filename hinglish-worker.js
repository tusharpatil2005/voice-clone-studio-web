import { AksharaLP } from "./hinglish/aksharalp.mjs";

let model;
self.onmessage = async ({ data: text }) => {
  try {
    model ??= await AksharaLP.load(new URL("./hinglish/", self.location.href).href);
    self.postMessage({ output: model.transliterate(text).output });
  } catch {
    self.postMessage({ error: "The Hinglish model could not load. Try again in a moment." });
  }
};
