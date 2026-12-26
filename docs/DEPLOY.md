# Deploy the demo (Hugging Face Space, free, no API key)

Status: the app and the demo page were tested locally with Uvicorn.
**The Docker build and the Space itself were NOT tested** (no Docker on the build machine).
The first build on Hugging Face is the real test of the `Dockerfile`.

## What visitors will see
- A page at `/` where they type a question and see CACHE HIT or LLM (miss), the similarity
  score (0 to 1: how close two questions are in meaning), and the closest stored question.
- A banner that says the LLM is **simulated** (no key). Cache hits are real stored FAQ answers.
- API docs at `/docs`; `GET /healthz`, `POST /v1/ask`, `GET /v1/stats`.

## Steps
1. **Commit your work** to git first (the script uploads the last commit, not loose files).
2. On huggingface.co create a **New Space**: SDK = **Docker**, template = **Blank**,
   hardware = **CPU basic (free)**, visibility = public.
3. Make an access token: Settings, Access Tokens, role **write**. Keep it private.
4. From the repo root, in PowerShell:
   ```powershell
   .\deploy\huggingface\push_to_space.ps1 -SpaceId "YOUR_USERNAME/semantic-faq-cache"
   ```
   Git asks for a username (your Hugging Face name) and a password (paste the **token**).
5. Open the Space page and watch the **Logs** tab. The first build downloads PyTorch and the
   embedding model, so expect several minutes. When the log shows Uvicorn running, open the app.

## How you update it later
Edit and test locally, `git commit`, `git push` to GitHub (backup), then run the script again.
It force-pushes a fresh copy to the Space, which rebuilds and restarts.

## Things to know
- **Free Spaces sleep** when nobody visits. The next visitor waits for a restart, and the
  in-memory cache starts again from the stored FAQs.
- **Never put a key in git.** If you later add a real LLM, set `FAQ_LLM_PROVIDER` and the key
  in the Space's **Settings, Variables and secrets** page.
- **Before using a real key, add protection to the API** (an API key header + rate limit).
  Right now anyone with the URL can call `/v1/ask`; with the fake LLM that costs nothing.
- If the build fails, copy the error from the Logs tab. Likely spots: the PyTorch CPU wheel
  line or the model download line in the Dockerfile.
