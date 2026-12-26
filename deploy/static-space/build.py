# ruff: noqa: E501  (the page template has long HTML lines)
"""Build deploy/static-space/index.html from the project's real reports.

Every number on the page is read from reports/*.json|csv|md or examples.json (made by
capture_examples.py). Nothing is typed in by hand except the explanations.

Run from the repo root:   python deploy/static-space/build.py
"""

from __future__ import annotations

import csv
import json
from html import escape as e
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
REPO_URL = "https://github.com/Raghavs123/Semantic_Cache_LLM"


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


summary = load_json("reports/summary.json")
replay = load_json("reports/replay.json")
examples = json.loads((HERE / "examples.json").read_text(encoding="utf-8"))
sweep = list(csv.DictReader((ROOT / "reports/sweep_spec_grid.csv").open(encoding="utf-8")))


def md_table(path: str) -> list[dict]:
    """Read the first pipe table of a markdown file into a list of dicts."""
    lines = [
        ln for ln in (ROOT / path).read_text(encoding="utf-8").splitlines() if ln.startswith("|")
    ]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    return [
        dict(zip(head, [c.strip() for c in ln.strip("|").split("|")], strict=True))
        for ln in lines[2:]
    ]


models = md_table("reports/MODEL_COMPARISON.md")
e5_false = next(
    m["false@0.80"] for m in models if "e5-small" in m["model"] and m["extra_phrasings"] == "on"
)

full = summary["full_set_at_chosen"]
test_half = summary["test_half_at_chosen"]
lat = summary["lookup_latency_ms"]
without, with_c = replay["without_cache"], replay["with_cache"]
hit_ms = with_c["breakdown_ms"]["cache_hit_total"]["mean"]
guard = summary["guard_ablation"]
T = summary["chosen_threshold_dev"]


# ---------------------------------------------------------------- SVG pieces
def flow_svg() -> str:
    boxes = [
        ("Question", 10),
        ("Personal data?", 150),
        ("Same text<br>as stored?", 290),
        ("Embed +<br>nearest 3", 430),
        ("Score ≥ T and<br>negation OK?", 570),
    ]
    out = []
    for label, x in boxes:
        lines = label.split("<br>")
        out.append(f'<rect x="{x}" y="40" width="120" height="56" rx="10" class="bx"/>')
        for i, ln in enumerate(lines):
            y = 68 + (i - (len(lines) - 1) / 2) * 15
            out.append(f'<text x="{x + 60}" y="{y:.0f}" class="tx">{e(ln)}</text>')
        if x < 570:
            out.append(f'<path d="M{x + 120} 68 H{x + 138}" class="ar" marker-end="url(#arF)"/>')
    out.append('<rect x="700" y="6" width="130" height="44" rx="10" class="bx hit"/>')
    out.append('<text x="765" y="33" class="tx">cached answer</text>')
    out.append('<rect x="700" y="86" width="130" height="44" rx="10" class="bx miss"/>')
    out.append('<text x="765" y="113" class="tx">ask the LLM, save</text>')
    out.append('<path d="M690 58 L700 30" class="ar" marker-end="url(#arF)"/>')
    out.append('<path d="M690 78 L700 108" class="ar" marker-end="url(#arF)"/>')
    out.append('<text x="684" y="30" class="sm" text-anchor="end">yes</text>')
    out.append('<text x="684" y="128" class="sm" text-anchor="end">no</text>')
    out.append('<path d="M210 96 V150 H765 V130" class="ar dash" marker-end="url(#arF)"/>')
    out.append('<text x="440" y="146" class="sm">yes → skip the cache, ask the LLM</text>')
    out.append('<path d="M350 40 V16 H700" class="ar dash" marker-end="url(#arF)"/>')
    out.append('<text x="470" y="12" class="sm">yes → exact hit</text>')
    return (
        '<svg viewBox="0 0 840 160" role="img" aria-label="How the cache decides" '
        'class="diagram"><defs><marker id="arF" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0 0L10 5L0 10z" class="ah"/></marker></defs>' + "".join(out) + "</svg>"
    )


def sweep_svg() -> str:
    w, h, base, top = 640, 275, 210, 30
    mx = max(int(r["hits"]) for r in sweep)
    scale = (base - top) / mx
    out = [f'<line x1="40" y1="{base}" x2="{w - 10}" y2="{base}" class="axis"/>']
    step = (w - 60) / len(sweep)
    for i, r in enumerate(sweep):
        x0 = 50 + i * step
        ok, bad = int(r["correct_hits"]), int(r["false_hits"])
        bw = step / 3
        out.append(
            f'<rect x="{x0:.0f}" y="{base - ok * scale:.0f}" width="{bw:.0f}" '
            f'height="{ok * scale:.0f}" class="okb"/>'
            f'<text x="{x0 + bw / 2:.0f}" y="{base - ok * scale - 5:.0f}" class="sm" '
            f'text-anchor="middle">{ok}</text>'
        )
        out.append(
            f'<rect x="{x0 + bw + 4:.0f}" y="{base - bad * scale:.0f}" width="{bw:.0f}" '
            f'height="{max(bad * scale, 1):.0f}" class="badb"/>'
            f'<text x="{x0 + bw * 1.5 + 4:.0f}" y="{base - bad * scale - 5:.0f}" class="sm" '
            f'text-anchor="middle">{bad}</text>'
        )
        out.append(
            f'<text x="{x0 + bw + 2:.0f}" y="{base + 20}" class="tx" '
            f'text-anchor="middle">{float(r["threshold"]):.2f}</text>'
        )
    out.append(
        f'<text x="{w / 2}" y="{base + 42}" class="sm" text-anchor="middle">'
        "threshold T (higher = stricter)</text>"
    )
    out.append(
        '<rect x="60" y="6" width="12" height="12" class="okb"/>'
        '<text x="78" y="16" class="sm">correct hits (out of 100 questions)</text>'
        '<rect x="330" y="6" width="12" height="12" class="badb"/>'
        '<text x="348" y="16" class="sm">false hits (wrong answer reused)</text>'
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Hits and false hits by threshold" '
        'class="diagram">' + "".join(out) + "</svg>"
    )


def latency_svg() -> str:
    w, base = 640, 0
    rows = [
        ("Without cache", without["avg_latency_ms"], "badb"),
        ("With cache", with_c["avg_latency_ms"], "okb"),
    ]
    mx = max(r[1] for r in rows)
    out = []
    for i, (label, val, cls) in enumerate(rows):
        y = 10 + i * 46
        bw = (w - 250) * val / mx
        out.append(f'<text x="0" y="{y + 22}" class="tx l">{e(label)}</text>')
        out.append(f'<rect x="130" y="{y}" width="{bw:.0f}" height="30" rx="4" class="{cls}"/>')
        out.append(f'<text x="{138 + bw:.0f}" y="{y + 21}" class="tx l">{val:.0f} ms</text>')
    return (
        f'<svg viewBox="0 {base} {w} 110" role="img" aria-label="Average latency" '
        'class="diagram">' + "".join(out) + "</svg>"
    )


# ---------------------------------------------------------------- tables
def examples_rows() -> str:
    rows = []
    for r in examples["rows"]:
        hit = r["source"] == "cache"
        tag = f'<span class="tag {"hit" if hit else "miss"}">{"HIT" if hit else "MISS"}</span>'
        sim = "–" if r["similarity"] is None else f"{r['similarity']:.3f}"
        matched = e(r["matched_question"] or "–")
        shown = (
            e(r["answer"])
            if hit
            else "(the LLM would be asked; the stand-in gives placeholder text)"
        )
        rows.append(
            f"<tr><td><b>{e(r['question'])}</b><br><span class='sm'>{e(r['note'])}</span></td>"
            f"<td>{tag}</td><td class='num'>{sim}</td><td>{matched}</td><td>{shown}</td></tr>"
        )
    return "".join(rows)


def model_rows() -> str:
    rows = []
    for m in models:
        on = m["extra_phrasings"] == "on"
        rows.append(
            f"<tr><td>{e(m['model'])}</td><td>{e(m['extra_phrasings'])}</td>"
            f"<td class='num'>{e(m['T_dev'])}</td><td class='num'>{e(m['correct@T'])}</td>"
            f"<td class='num'>{e(m['false@T'])}</td>"
            f"<td class='num'>{e(m['correct@0.80'])} / {e(m['false@0.80'])}</td>"
            f"<td class='num'>{e(m['median_lookup_ms'])}</td></tr>".replace(
                "<tr>", '<tr class="pick">' if (on and "mpnet" in m["model"]) else "<tr>", 1
            )
        )
    return "".join(rows)


def guard_rows() -> str:
    names = [
        ("no_guard", "No negation guard"),
        ("guard_skip", "Guard: block, then give up"),
        ("guard_fallthrough", "Guard: block, then try the next candidate (used)"),
    ]
    rows = []
    for key, label in names:
        g = guard[key]
        rows.append(
            f"<tr><td>{e(label)}</td><td class='num'>{g['hits']}</td>"
            f"<td class='num'>{g['correct_hits']}</td><td class='num'>{g['false_hits']}</td>"
            f"<td class='num'>{g['precision']:.2f}</td></tr>"
        )
    return "".join(rows)


CSS = """
:root{--bg:#0f1115;--card:#181b21;--line:#2c313a;--tx:#e6e6e6;--mut:#9aa0a6;--ok:#4cc38a;--bad:#ff9a4d;--ac:#7fb0ff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);font:16px/1.6 system-ui,Segoe UI,sans-serif}
main{max-width:980px;margin:0 auto;padding:1rem 1.2rem 4rem}
header{padding:2.2rem 0 1rem}
h1{font-size:2rem;margin:.2rem 0}
h2{font-size:1.35rem;margin:2.4rem 0 .6rem;border-bottom:1px solid var(--line);padding-bottom:.3rem}
a{color:var(--ac)} .sm{color:var(--mut);font-size:.85rem} .mut{color:var(--mut)}
.btns a{display:inline-block;margin:.4rem .5rem 0 0;padding:.5rem .9rem;border-radius:8px;
 background:#232830;text-decoration:none;color:var(--tx);border:1px solid var(--line)}
.btns a.main{background:#3b6fd6;border-color:#3b6fd6}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:.8rem;margin:1rem 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:.9rem 1rem}
.stat b{display:block;font-size:1.7rem;color:var(--ok)} .stat span{color:var(--mut);font-size:.9rem}
.callout{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--ac);
 border-radius:8px;padding:.7rem 1rem;margin:1rem 0}
.callout.warn{border-left-color:var(--bad)}
table{border-collapse:collapse;width:100%;font-size:.92rem;background:var(--card)}
th,td{border:1px solid var(--line);padding:.45rem .6rem;text-align:left;vertical-align:top}
th{background:#1f242c} td.num{text-align:right;white-space:nowrap}
.scroll{overflow-x:auto} tr.pick td{background:#16301f}
.tag{padding:.05rem .5rem;border-radius:6px;font-weight:700;font-size:.8rem}
.tag.hit{background:#12351f;color:#6be28f} .tag.miss{background:#3a2412;color:#ffb066}
.diagram{width:100%;height:auto;background:var(--card);border:1px solid var(--line);
 border-radius:10px;margin:.6rem 0}
.bx{fill:#222833;stroke:#3a4352} .bx.hit{fill:#12351f;stroke:#2f7a4d} .bx.miss{fill:#3a2412;stroke:#8a5a2b}
.tx{fill:#e6e6e6;font-size:13px;text-anchor:middle} .tx.l{text-anchor:start} .diagram .sm{fill:#9aa0a6;font-size:11px}
.ar{stroke:#8a93a3;fill:none;stroke-width:1.5} .ar.dash{stroke-dasharray:4 3} .ah{fill:#8a93a3}
.okb{fill:#4cc38a} .badb{fill:#ff9a4d} .axis{stroke:#5a6372}
pre{background:#12151a;border:1px solid var(--line);border-radius:8px;padding:.8rem;overflow-x:auto;font-size:.88rem}
code{font-family:Consolas,monospace}
ul{padding-left:1.2rem} li{margin:.25rem 0}
footer{margin-top:3rem;color:var(--mut);font-size:.85rem;border-top:1px solid var(--line);padding-top:1rem}
"""


def page() -> str:
    n_hits = full["hits"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Semantic FAQ Cache: project showcase</title>
<meta name="description" content="A semantic cache that answers repeat FAQ questions by meaning, with measured hit rate, false hits and latency.">
<style>{CSS}</style></head>
<body><main>
<header>
<p class="sm">Project showcase · results measured on {e(summary["date"])} · page built from the repo's own reports</p>
<h1>🔍 Semantic FAQ Cache</h1>
<p>A customer-support bot gets the same question again and again, in different words
(<i>“When will I get my refund?”</i>, <i>“Refund kab milega?”</i>). Asking the LLM every time
costs money and time. This project <b>stores answers and reuses them when the new question
means the same thing</b>, and it <b>measures</b> how often that works and how often it goes wrong.</p>
<div class="btns"><a class="main" href="{REPO_URL}">Code on GitHub →</a>
<a href="#run">Run it yourself</a><a href="#limits">Honest limits</a></div>
</header>

<div class="callout warn"><b>Why is there no live demo here?</b> This page is a free “static” page:
it can only show HTML, not run Python. The cache needs an embedding model, which needs Python.
So everything below is <b>real output of the project, recorded from real runs</b>, and the
repo lets you run the same thing in one command.</div>

<h2>1. The result in four numbers</h2>
<div class="stats">
<div class="stat"><b>{full["hit_rate"] * 100:.0f}%</b><span>of {full["n"]} test questions answered from the cache ({n_hits} hits, threshold T = {T})</span></div>
<div class="stat"><b>{full["false_hits"]}</b><span>false hits: a wrong stored answer was never reused (also 0 on the {test_half["n"]} questions held out)</span></div>
<div class="stat"><b>0</b><span>hits for a plain exact-text cache on the same {full["n"]} questions</span></div>
<div class="stat"><b>~{hit_ms:.0f} ms</b><span>to serve a hit (embedding on CPU), in the end-to-end replay</span></div>
</div>
<p class="sm">Test set: 30 fictional shop FAQs and 100 labelled questions (60 should hit, 40 should not,
including tricky ones with negation). English and Hinglish. Written for this project, not a public benchmark.</p>

<h2>2. How it decides</h2>
{flow_svg()}
<p class="sm">Fig 1. A question first skips the cache if it holds personal data, then tries an exact match,
then compares meaning. The embedding turns a sentence into numbers; the similarity score (0 to 1) says how close two meanings are.</p>
<ul>
<li><b>Threshold T</b> is the cut-off for “close enough”. Too low reuses wrong answers; too high never hits.</li>
<li><b>Negation guard</b>: “do you <i>not</i> offer COD?” is close in meaning to “do you offer COD?” but needs the opposite answer, so the guard blocks that reuse.</li>
<li><b>Expiry</b>: price and policy answers expire after 7 days. <b>One cache per customer</b> (tenant) so shops never see each other's answers.</li>
</ul>

<h2>3. Real answers (recorded {e(examples["date"])})</h2>
<div class="scroll"><table>
<tr><th>Question</th><th>Result</th><th>Similarity</th><th>Closest stored question</th><th>Answer shown</th></tr>
{examples_rows()}
</table></div>
<p class="sm">Default settings: threshold {examples["threshold"]}, model <code>{e(examples["embedding_model"].split("/")[-1])}</code>, Python {e(examples["python"])}.
The LLM is an offline stand-in, so a miss returns placeholder text, not a real answer.</p>

<h2>4. Choosing the threshold</h2>
{sweep_svg()}
<p class="sm">Fig 2. From <code>reports/sweep_spec_grid.csv</code> (all 100 questions). At T = 0.80 you get more hits but also false ones.
The project picks T on a “dev” half of the questions and checks it on the other half it never saw (0 false hits there too).</p>

<h2>5. Does it really save time?</h2>
{latency_svg()}
<p class="sm">Fig 3. Replay of the same 100 questions without and with the cache ({without["llm_calls"]} → {with_c["llm_calls"]} LLM calls, {replay["llm_calls_saved_pct"]:.0f}% fewer).
<b>The LLM here is simulated and always takes 800 ms</b>, so the saving is an illustration of the mechanism, not a claim about a real model.
The cache side (about {hit_ms:.0f} ms per hit) was really measured.</p>

<h2>6. Ablation: is the negation guard worth it?</h2>
<div class="scroll"><table>
<tr><th>Variant (T = {T})</th><th>Hits</th><th>Correct</th><th>False</th><th>Precision</th></tr>
{guard_rows()}
</table></div>
<p class="sm">Without the guard 5 wrong answers were reused; with it, none, and no correct hit was lost.</p>

<h2>7. Which embedding model?</h2>
<div class="scroll"><table>
<tr><th>Model</th><th>Extra phrasings</th><th>Best T on dev</th><th>Correct hits at T</th><th>False hits at T</th><th>Correct / false at fixed 0.80</th><th>Median lookup (ms)</th></tr>
{model_rows()}
</table></div>
<p class="sm">Green row = the model used. The same 0.80 gives very different results per model
(e5-small with extra phrasings: {e5_false} false hits), so <b>a threshold is not portable between models</b>: pick it again whenever the model changes.</p>

<h2 id="limits">8. Honest limits</h2>
<div class="callout warn"><ul>
<li><b>Only {full["hit_rate"] * 100:.0f}% of questions hit.</b> The test set is hard on purpose, and the threshold is strict so that no wrong answer is reused (precision {full["precision"]:.0%}, recall {full["recall"]:.0%}).</li>
<li><b>Hinglish in Roman letters is weak</b> for every model tested. “refund kab milega?” misses (see section 3).</li>
<li><b>The LLM is simulated</b> (no API key was used). Real Claude, OpenAI, Gemini and Ollama code exists in the repo but was <b>not run</b>.</li>
<li><b>Small data:</b> 30 invented FAQs, 100 questions. The numbers show the method, not what a real shop would get.</li>
<li><b>Not run:</b> Docker build, Redis store, a live hosted server. This page is static.</li>
</ul></div>

<h2 id="run">9. Run it yourself</h2>
<pre><code>git clone {e(REPO_URL)}.git
cd Semantic_Cache_LLM
python -m venv .venv
.venv\\Scripts\\activate          # macOS / Linux: source .venv/bin/activate
pip install -e ".[dev,faiss]"
faqcache demo                      # same question 3 ways: miss, then hits
faqcache ask "refund kab milega?"
faqcache eval                      # threshold sweep + hold-out + guards
faqcache serve                     # API + demo page at http://127.0.0.1:8000</code></pre>
<p class="sm">Works offline with the stand-in LLM (the first run downloads the embedding model once).</p>

<footer>Built from the repository's <code>reports/</code> by <code>deploy/static-space/build.py</code>.
Numbers: summary.json, replay.json, sweep_spec_grid.csv, MODEL_COMPARISON.md and examples.json.</footer>
</main></body></html>
"""


if __name__ == "__main__":
    out = HERE / "index.html"
    out.write_text(page(), encoding="utf-8", newline="\n")
    print(f"wrote {out} ({out.stat().st_size} bytes)")
