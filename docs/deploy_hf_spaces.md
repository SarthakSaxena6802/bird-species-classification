# Hosting the demo

> **Check this first (checked November 2026):** Hugging Face's docs still list a free CPU tier, but many users
> report that new free accounts can no longer create Docker (or Gradio) Spaces on it, and the Docker option
> shows as paid. If the Docker SDK is marked paid on your account, skip the Hugging Face steps below and use
> the options in the next section. We measured the app with the real 5-fold model at about **340 MB of
> memory at start and 530 MB after a few predictions**, so it does **not** fit Render's free 512 MB tier either.

## Options when there is no free always-on host

1. **Run it on your own computer** (always works, nothing to sign up for):
   ```
   .venv\Scripts\activate
   uvicorn api.main:app --port 8000
   ```
   Open <http://localhost:8000>. Record the demo video from this.
2. **Give the audience a public link while your laptop is on** (Cloudflare quick tunnel: free, no account).
   Install `cloudflared` (<https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/>), keep the
   `uvicorn` window running, and in a second window run:
   ```
   cloudflared tunnel --url http://localhost:8000
   ```
   It prints a `https://....trycloudflare.com` address. It works only while both windows are open, the address
   changes every time, there is no uptime guarantee, and anyone who has the link can upload files to your
   computer's app, so stop it when you are done. Not tested on this project's machine.
3. **Google Cloud Run** has an always-free monthly quota and scales to zero, but it needs a Google Cloud
   billing account (a card). Give the container at least 1 GiB of memory. Not tested here.
4. **Streamlit Community Cloud** (free, public link, Python): see [deploy_streamlit.md](deploy_streamlit.md).
5. **Hugging Face Spaces**, only if your account really offers a free CPU Space for Docker. Steps below.

---

## Hugging Face Spaces steps

You get a link like `https://<user>-bird-species-detector.hf.space` that opens the UI, with the API
docs at `/docs`. It uses the same `Dockerfile` as local Docker. Needs a free Hugging Face account.

### Before you start
You need the exported model: `model.onnx` and `meta.json` (from `python -m src.run_all`, which puts them
in `finish_bundle.zip`, or from `python -m src.export_onnx --run outputs/<run> --out model`).
Test locally first: copy them to `model/`, then `docker build -t bird-api .` and
`docker run -p 8000:8000 bird-api`, and open <http://localhost:8000>.

### Steps
1. **Create the Space.** huggingface.co -> New -> Space. Name: `bird-species-detector`. SDK: **Docker**
   (Blank template). Visibility: Public. Create.
2. **Create an access token** (Settings -> Access Tokens -> New token, role **Write**). You will use it
   as the password when git asks.
3. **Clone the Space** (an empty git repo) next to your project:
   ```
   git clone https://huggingface.co/spaces/<your-hf-username>/bird-species-detector
   cd bird-species-detector
   ```
4. **Copy the files in** (PowerShell, from the project folder; adjust the path to the cloned Space):
   ```
   $s = "..\bird-species-detector"
   Copy-Item Dockerfile, requirements-deploy.txt $s
   Copy-Item -Recurse src, api, app, model $s
   ```
   `model/` must contain `model.onnx` and `meta.json`. Do not copy `data/`, `outputs/` or `.venv/`.
5. **Add `README.md` to the Space** with exactly this header (the Space reads it to know the port):
   ```
   ---
   title: Bird Species Detector
   emoji: 🐦
   sdk: docker
   app_port: 8000
   ---

   Upload a short wild recording and get the most likely species (87 birds, insects and a frog).
   API docs at /docs.
   ```
6. **Track the model with Git LFS** (Hugging Face rejects normal git files over 10 MB, and `model.onnx`
   is about 82 MB, because it holds all 5 fold models):
   ```
   git lfs install
   git lfs track "*.onnx"
   git add .gitattributes
   ```
7. **Push:**
   ```
   git add .
   git commit -m "Bird species detector"
   git push
   ```
   Username: your Hugging Face username. Password: the token from step 2.
8. **Wait for the build** (about 5 to 10 minutes; watch the Logs tab on the Space). When the status says
   *Running*, open the Space link. `/` redirects to the UI; try one of the training clips.
9. Put the link in the main README and on your CV.

### If something goes wrong
| Problem | Likely cause and fix |
|---|---|
| Build fails at `COPY model ./model` | `model/` was not copied, or is empty. Check step 4. |
| "Model not loaded" (503) | `meta.json` or `model.onnx` is missing from `model/`. |
| Push rejected: file too large | LFS not set up. Redo step 6 before committing the model. |
| Space shows "Application error" | Open the Logs tab and read the last lines. A port mismatch means `app_port: 8000` is missing from the Space README. |
| Very slow first prediction | The free Space went to sleep and is waking up. Wait about a minute. |

Notes: the free Space has no GPU, which is fine (the 5-fold model answers in about 0.1 s on a CPU).
Hugging Face Spaces is the only host verified in this guide. Render would need the Dockerfile to listen on
the port Render provides, which has not been tested here.
