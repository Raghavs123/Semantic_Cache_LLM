# Deploying the project

Two ways. Neither has been run on a real host yet (no Docker on the build machine, and the
Hugging Face account was used only to look at the "New Space" form).

## Option A: free static showcase page (Hugging Face "Static" Space)  <- chosen

Hugging Face marks the **Gradio** and **Docker** Space types as **paid (PRO)**; only **Static**
is free (seen on the New Space form, 26 Dec 2026). A static Space cannot run Python, so it
cannot run the cache. Instead it shows the project's **real measured results**.

Files: `deploy/static-space/`
- `build.py` makes `index.html` from `reports/*` and `examples.json` (no hand-typed numbers).
- `capture_examples.py` re-runs six example questions through the real cache.
- `README.md` holds the Space settings (`sdk: static`).
- `push_static_space.ps1` uploads `index.html` + `README.md` to your Space.

Steps:
1. huggingface.co, New Space: owner = you, name = `semantic-faq-cache`, SDK = **Static**,
   template = Blank, visibility = Public. Create it.
2. Settings, Access Tokens, make a token with role **write**. Keep it private.
3. From the repo root in PowerShell:
   ```powershell
   Set-ExecutionPolicy -Scope Process Bypass      # only if scripts are blocked
   .\deploy\static-space\push_static_space.ps1 -SpaceId "YOUR_USERNAME/semantic-faq-cache"
   ```
   Git asks for a username (your Hugging Face name) and a password (paste the **token**).
4. Open `https://huggingface.co/spaces/YOUR_USERNAME/semantic-faq-cache`. A static Space is
   live in seconds.

To refresh after re-running experiments: `python deploy/static-space/capture_examples.py`
(needs the project installed), then `python deploy/static-space/build.py`, then step 3 again.

## Option B: live demo with a real server (needs a paid plan or another host)

The app also serves a demo page at `/` (`src/faqcache/demo_page.py`) and has a `Dockerfile`.
- **Hugging Face Docker Space (needs PRO):** `deploy/huggingface/push_to_space.ps1` and
  `SPACE_README_HEADER.md` are ready; the Docker build was never tested.
- **Other hosts** (Render, Cloud Run, Fly.io, Koyeb): free tiers are usually 512 MB RAM and
  often ask for a card. The embedding model (about 1 GB) will not fit; a smaller model means
  choosing a new threshold again.

Before using a real LLM key on any public server, add an API-key check and rate limit
(anyone with the URL can call `/v1/ask`). Never put a key in git.

## Run it locally (works today)
```powershell
uvicorn faqcache.api:app --port 8000     # demo page at http://127.0.0.1:8000
```
