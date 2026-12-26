# ruff: noqa: E501  (embedded HTML/JavaScript: long lines are fine here)
"""A one-page demo UI served at "/" so visitors can try the cache in a browser.

Plain HTML + a little JavaScript, no build step. The page only calls the API's own
`/v1/ask` and `/v1/stats`. Everything a visitor types is shown with `textContent`
(never `innerHTML`), so a question like `<script>` cannot run as code.
"""

DEMO_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Semantic FAQ Cache: live demo</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 760px; margin: 2rem auto; padding: 0 1rem;
         background: #0f1115; color: #e6e6e6; line-height: 1.5; }
  h1 { font-size: 1.5rem; margin-bottom: .2rem; }
  .sub { color: #9aa0a6; margin-top: 0; }
  .note { background: #2a2410; border: 1px solid #6b5a14; padding: .6rem .8rem; border-radius: 8px;
          font-size: .9rem; }
  form { display: flex; gap: .5rem; margin: 1rem 0 .5rem; }
  input[type=text] { flex: 1; padding: .6rem; border-radius: 8px; border: 1px solid #3a3f47;
                     background: #181b21; color: inherit; font-size: 1rem; }
  button { padding: .6rem 1rem; border-radius: 8px; border: 0; background: #4f8cff; color: #fff;
           font-size: 1rem; cursor: pointer; }
  .chips button { background: #232830; font-size: .85rem; padding: .35rem .6rem; margin: 0 .3rem .4rem 0; }
  .result { border: 1px solid #3a3f47; border-radius: 10px; padding: .8rem 1rem; margin-top: 1rem;
            background: #181b21; }
  .tag { display: inline-block; padding: .1rem .5rem; border-radius: 6px; font-weight: 600; }
  .hit { background: #12351f; color: #6be28f; }
  .miss { background: #3a2412; color: #ffb066; }
  .meta { color: #9aa0a6; font-size: .9rem; }
  .answer { white-space: pre-wrap; margin-top: .5rem; }
  footer { margin-top: 2rem; color: #9aa0a6; font-size: .85rem; }
  a { color: #7fb0ff; }
</style>
</head>
<body>
<h1>Semantic FAQ Cache</h1>
<p class="sub">Ask a question about a fictional shop (DemoMart). If it means the same as a stored FAQ,
the answer comes from the cache. If not, the bot asks the LLM.</p>

<div class="note" id="note">Loading status&hellip;</div>

<form id="f">
  <input type="text" id="q" maxlength="1000" placeholder="Type a question, English or Hinglish" required>
  <button type="submit">Ask</button>
</form>

<p class="meta">Try these (with the default settings the first three hit the cache, the last three miss;
the Hinglish one misses because romanised Hindi is this model's weak spot):</p>
<div class="chips" id="chips"></div>
<div id="out"></div>

<footer>
  How to read it: <b>CACHE HIT</b> = answered from stored FAQs, no LLM call.
  <b>LLM (miss)</b> = no stored question was close enough, so the LLM was asked.
  &ldquo;Similarity&rdquo; is a score from 0 to 1 for how close two questions are in meaning.
  API docs: <a href="/docs">/docs</a>.
</footer>

<script>
// Measured with the default settings (threshold 0.83, multilingual-mpnet model):
// the first three hit the cache (the first two by meaning), the last three miss.
const EXAMPLES = [
  "How many days will the refund take?",
  "Do you offer cash on delivery?",
  "How can I track my order?",
  "Do you not offer cash on delivery?",
  "refund kab milega?",
  "What is the capital of Japan?"
];

const out = document.getElementById("out");
const q = document.getElementById("q");

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;   // textContent: never HTML
  return e;
}

function show(r) {
  out.replaceChildren();
  const box = el("div", "result");
  const hit = r.source === "cache";
  box.append(el("span", "tag " + (hit ? "hit" : "miss"), hit ? "CACHE HIT" : "LLM (miss)"));
  const sim = r.similarity === null ? "-" : r.similarity.toFixed(3);
  box.append(el("span", "meta", "  " + r.latency_ms.toFixed(0) + " ms  |  similarity " + sim +
                "  |  reason: " + r.reason));
  if (r.matched_question) box.append(el("div", "meta", "closest stored question: " + r.matched_question));
  box.append(el("div", "answer", r.answer));
  out.append(box);
}

async function ask(text) {
  out.replaceChildren(el("div", "meta", "Thinking..."));
  try {
    const res = await fetch("/v1/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: text})
    });
    if (!res.ok) throw new Error("server said " + res.status);
    show(await res.json());
  } catch (err) {
    out.replaceChildren(el("div", "meta", "Error: " + err.message));
  }
}

document.getElementById("f").addEventListener("submit", (ev) => { ev.preventDefault(); ask(q.value.trim()); });

const chips = document.getElementById("chips");
for (const ex of EXAMPLES) {
  const b = el("button", "", ex);
  b.type = "button";
  b.addEventListener("click", () => { q.value = ex; ask(ex); });
  chips.append(b);
}

fetch("/v1/stats").then(r => r.json()).then(s => {
  const note = document.getElementById("note");
  note.textContent = s.provider.startsWith("fake")
    ? "Demo mode: on a miss, the answer comes from a SIMULATED LLM (placeholder text and a fixed delay). " +
      "Cache hits are real stored FAQ answers. Stored questions: " + s.cache_entries + "."
    : "LLM provider: " + s.provider + ". Stored questions: " + s.cache_entries + ".";
}).catch(() => { document.getElementById("note").textContent = "Status unavailable."; });
</script>
</body>
</html>
"""
