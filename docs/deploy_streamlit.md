# Deploy the demo on Streamlit Community Cloud (free, public link)

You get a public address like `https://<app-name>.streamlit.app` that anyone can open and upload a clip to.
It needs a free Streamlit account (sign in with GitHub) and the repository to be public.

**Status:** the app was tested on a laptop, including with the real model, a real recording, a bad file and
a missing model. It has **not** been deployed on Streamlit's servers from here, so the steps below come from
Streamlit's documentation. With the real 5-fold model the app used about 225 MB after loading and 420 to
480 MB after predictions. Streamlit's forum says apps are guaranteed about 1 GB (up to about 2.7 GB), so
this should fit. Free apps go to sleep when nobody visits and wake up on the next visit.

## Try it on your computer first
```
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app/app.py
```
Run it from the project folder (the one that contains `src/`). Open the address it prints
(`http://localhost:8501`), upload a clip from `data\NIPS4B_BIRD_CHALLENGE_TRAIN_TEST_WAV\test\`, and check you
see the spectrogram and the bar chart. It reads the model from the `model/` folder.

## Deploy
The model file is 79 MB and is **not** in git (it is git-ignored). Streamlit starts from a fresh clone of your
repository, so we give it the model through a GitHub release instead. The app downloads it the first time it
starts.

**Step 1. Publish the model as a GitHub release.**
1. On GitHub, open your repository -> **Releases** -> **Draft a new release**.
2. Tag: type `model-v1` and choose **Create new tag**. Title: `model v1`.
3. Drag these two files into the box "Attach binaries": `model/model.onnx` and `model/meta.json` (from your
   project folder). Keep the names exactly.
4. Click **Publish release**.
5. The download folder is `https://github.com/<your-github-username>/<your-repo-name>/releases/download/model-v1`.
   Check it: open `<that address>/meta.json` in a browser. It should download or show a small file.

**Step 2. Create the app.**
1. Go to share.streamlit.io and sign in with GitHub (allow access when asked).
2. Click **Create app** -> **Deploy a public app from GitHub**.
3. Repository: your repository. Branch: `main`. **Main file path: `streamlit_app/app.py`**.
4. Click **Advanced settings**:
   - Python version: **3.11** (or 3.12). Avoid the newest version, because audio libraries can lag behind it.
   - Secrets: paste exactly one line, with your own username and repository name:
     ```
     MODEL_URL_BASE = "https://github.com/<your-github-username>/<your-repo-name>/releases/download/model-v1"
     ```
5. Click **Deploy**.

**Step 3. Wait and test.** The first build takes a few minutes; the first page load then downloads the model
(79 MB). Upload a test clip. Put the app's address in the README and in your slides.

Streamlit installs the packages from `streamlit_app/requirements.txt`, because it looks for the requirements file
next to the main file first (the repository's top-level `requirements.txt` also lists the heavy training
libraries like torch, which this app does not need).

## If something goes wrong
| What you see | Likely cause and fix |
|---|---|
| "The model could not be loaded ... MODEL_URL_BASE" | The secret is missing or misspelled. Open the app's **Settings -> Secrets** and check it. |
| The error mentions HTTP 404 | Wrong username, repository, tag, or file name. Open `<address>/model.onnx` in a browser to check. |
| Build fails, "no module named ..." | A package is missing from `streamlit_app/requirements.txt`. Add it, commit, push. |
| Build fails while installing `librosa` or `numba` | Choose Python 3.11 in the app's settings and reboot. |
| "This app has gone over its resource limits" | It ran out of memory. Reboot the app. If it repeats, tell the team, since the 5-fold model may need to be reduced to a single fold. |
| The page says the app is asleep | Click the button to wake it. It restarts in about a minute. |

## Updating the model later
Publish a new release (`model-v2`) with the new files, then change the number in the `MODEL_URL_BASE` secret
and reboot the app. The app only downloads when a file is missing, so changing files without changing the
release name does nothing until the app is rebuilt from scratch.
