"""Run a few questions through the REAL cache and save the outputs to examples.json.

The showcase page (index.html) shows these results, so every number on it comes from a
real run, not from typing. Run from the repo root:

    python deploy/static-space/capture_examples.py

Settings are the project defaults: multilingual-mpnet model, threshold 0.83, extra phrasings on.
The LLM is the offline stand-in (no key), so a "miss" answer is placeholder text.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import date
from pathlib import Path

from faqcache.config import Settings
from faqcache.factory import build_bot

QUESTIONS = [
    ("How many days will the refund take?", "same meaning as a stored FAQ, different words"),
    ("Do you offer cash on delivery?", "same meaning as a stored FAQ, different words"),
    ("How can I track my order?", "same words as a stored FAQ (exact match)"),
    ("Do you not offer cash on delivery?", "a negation: close in meaning, but not the same"),
    ("refund kab milega?", "Hinglish (romanised Hindi): the model's weak spot"),
    ("What is the capital of Japan?", "outside the FAQ topics"),
]


def main() -> None:
    settings = Settings(llm_provider="fake", fake_llm_latency_ms=0)
    bot = build_bot(settings)
    rows = []
    for question, note in QUESTIONS:
        ans = bot.ask(question)
        rows.append(
            {
                "question": question,
                "note": note,
                "source": ans.source,
                "reason": ans.reason,
                "similarity": None if ans.similarity is None else round(ans.similarity, 3),
                "matched_question": ans.matched_question,
                "answer": ans.answer if ans.source == "cache" else None,
            }
        )
    out = {
        "date": date.today().isoformat(),
        "threshold": settings.threshold,
        "embedding_model": settings.embedding_model,
        "python": platform.python_version(),
        "rows": rows,
    }
    path = Path(__file__).with_name("examples.json")
    path.write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {path} ({len(rows)} rows)", file=sys.stderr)


if __name__ == "__main__":
    main()
