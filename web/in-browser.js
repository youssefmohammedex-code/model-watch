// Runs the demo without a server: the service's own Python code, in a background thread of the visitor's browser.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const ready = (async () => {
  const code = fetch("../modelwatch.zip").then((reply) => {
    if (!reply.ok) throw new Error(`modelwatch.zip: ${reply.status}`);
    return reply.arrayBuffer();
  });
  const python = await loadPyodide({ packages: ["numpy", "sqlalchemy"] });
  python.unpackArchive(await code, "zip");
  return python.runPython(`
import json
from modelwatch.demo import FIRST_SEED, Copy
from modelwatch.service import Problem

copy = None

def answer(action, news):
    global copy
    try:
        if action == "start":
            copy = Copy(FIRST_SEED if copy is None else None)
            return json.dumps(copy.view(), default=str)
        return json.dumps(copy.do(action, news), default=str)
    except Problem as problem:
        return json.dumps({"problem": problem.message})

answer
`);
})();
ready.catch(() => {}); // reported to whoever asks, below

onmessage = async ({ data: { id, action, news } }) => {
  try {
    postMessage({ id, reply: JSON.parse((await ready)(action, news)) });
  } catch (error) {
    console.error(error);
    postMessage({ id, failed: true });
  }
};
