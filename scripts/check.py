import os
from pathlib import Path

# Settings use paths relative to the project root (data/faqs.json, .env, logs/),
# so run from there no matter which folder this script was launched from.
os.chdir(Path(__file__).resolve().parents[1]) 

from faqcache.cache import SemanticCache          # noqa: E402
from faqcache.config import Settings              # noqa: E402
from faqcache.data import load_faqs               # noqa: E402
from faqcache.embeddings import build_embedder    # noqa: E402
from faqcache.stores import build_store           # noqa: E402

s = Settings()
emb = build_embedder(s.embedder, s.embedding_model)
cache = SemanticCache(emb, build_store("memory", emb.dim), threshold=s.threshold)
print("cached entries:", cache.seed(load_faqs(s.faqs_path)))
for q in ["How long does a refund take?", "How many days will the refund take?",
          "Why can't I cancel my order?", "What is the capital of Australia?"]:
    r = cache.lookup(q)
    best = r.candidates[0]
    print(f"{q:38} hit={str(r.hit):5} {r.reason:15} best={best.score:.3f} -> {best.entry.question}")