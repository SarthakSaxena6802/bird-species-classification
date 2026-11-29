# Multi-label Bird Species Classification (NIPS4B 2013)

**Live demo:** <https://bird-species-classification-kq5ndy3osvnjxovwypss67.streamlit.app/> (free Streamlit app: upload a short recording, get the most likely species;
it sleeps when idle, so the first visit can take a minute).

Given a short wild recording (up to 5 seconds), predict which of **87 species** (77 birds, 9 insects, 1 frog) are calling.
Several species can call in the same clip, so each species gets its own yes/no probability
(sigmoid + binary cross-entropy, not softmax). The score is **ROC-AUC**, as in the
[Kaggle competition](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/overview).

**Pipeline:** audio -> log-mel spectrogram (an image of the sound) -> CNN with transfer learning -> 87 probabilities
-> Grad-CAM explanations -> ONNX + quantization -> FastAPI -> Gradio UI -> Docker + hosting.

**Team roles:** lead (training pipeline, pretrained models, integration, deployment), data (spectrograms),
EDA, baseline model. Repo: <https://github.com/SarthakSaxena6802/bird-species-classification>

---

## Contents
1. [Set up from scratch](#1-set-up-from-scratch)
2. [Get the data](#2-get-the-data)
3. [How we work on GitHub](#3-how-we-work-on-github)
4. [Rules](#4-rules)
5. [Project layout](#5-project-layout)
6. [Shared conventions](#6-shared-conventions)
7. [Troubleshooting](#7-troubleshooting)
8. [Roadmap](#8-roadmap)

---

## 1. Set up from scratch

Do this once on your laptop.

### 1.1 Install the tools
- **Python 3.10 or newer** from <https://www.python.org/downloads/> (on Windows tick "Add Python to PATH").
- **Git** from <https://git-scm.com/downloads>.
- **VS Code** (recommended) from <https://code.visualstudio.com/>.
- A **GitHub account**, and the invitation to this repo accepted (see 1.2).

Check they work (open a terminal, which is PowerShell on Windows):
```
python --version
git --version
```
Both should print a version number.

### 1.2 Accept the repo invitation
The lead invites you by GitHub username. You get an email and a notification on github.com.
Open it and click **Accept invitation**. Until you accept, you cannot push anything (you will see a 403 error).
The invite expires after 7 days.

### 1.3 Tell git who you are
Use your own name and the email you used for GitHub:
```
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

### 1.4 Download the project
```
git clone https://github.com/SarthakSaxena6802/bird-species-classification.git
cd bird-species-classification
```
The first time you push, a browser window may open asking you to sign in to GitHub. Approve it.

### 1.5 Create your Python environment
A virtual environment is a private toolbox for this project, so its libraries never clash with other projects.
```
python -m venv .venv
.venv\Scripts\activate
```
On Mac/Linux, activate with `source .venv/bin/activate`. After activating, your prompt starts with `(.venv)`.
You must activate it **every time you open a new terminal** for this project.

If Windows blocks activation, run this once and try again:
```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 1.6 Install the libraries
```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
The first line installs the small CPU version of PyTorch (most of our laptops have no GPU).
Heavy training runs on Google Colab instead. Installing takes a few minutes.

### 1.7 Check everything works
```
python -c "import torch, timm, librosa; print(torch.__version__, timm.__version__, librosa.__version__)"
python -c "from src.config import load_config; c = load_config(overrides=['train.epochs=5']); print(c.model.name, c.train.epochs, c.audio.n_mels)"
```
The first prints three version numbers. The second prints `efficientnet_b0 5 128`.
Run both from the project folder (the one that contains `src/`).

---

## 2. Get the data

The data (about 1.1 GB) is **not in git**. Everyone downloads it once.

1. Log in to Kaggle, open the
   [competition data page](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/data),
   accept the rules if asked, and download the data.
2. Extract it (including the `.tar` / `.tar.gz` archives inside) into a folder called `data/` inside the project, so you get:

```
data/
  NIPS4B_BIRD_CHALLENGE_TRAIN_LABELS/
      numero_file_train.csv                 <- the labels: 687 rows x 89 columns
      nips4b_birdchallenge_espece_list.csv  <- species names for classes 1..87
      README.txt
  NIPS4B_BIRD_CHALLENGE_TRAIN_TEST_WAV/
      train/   nips4b_birds_trainfile001.wav ... (687 files)
      test/    nips4b_birds_testfile0001.wav ... (1000 files)
  NIPS4B_BIRD_CHALLENGE_TRAIN_TEST_MFCC/    (precomputed MFCC text files, optional)
```

3. Check: `data/NIPS4B_BIRD_CHALLENGE_TRAIN_LABELS/numero_file_train.csv` exists.

About the data:
- `numero_file_train.csv` has no header. Column 1 is the file number, columns 2 to 88 are 0/1 for classes 1 to 87,
  and column 89 is the clip duration in seconds.
- Audio is 44.1 kHz mono, between 1 and 5 seconds long.
- Only the 687 training clips have labels. The 1000 test clips are scored by uploading predictions to Kaggle.

`data/` is listed in `.gitignore`, so git ignores it. Never force-add it.

---

## 3. How we work on GitHub

`main` is protected. **Nobody pushes to it directly**, not even the lead. Every change goes through a
**pull request (PR)**, which the lead reviews and approves. This keeps `main` always working.

### The loop, for every task

**Step 1: Start from the latest code.**
```
git checkout main
git pull
```

**Step 2: Create your own branch** (a separate copy of the code for your task).
Name it `area/short-task`, for example `eda/label-stats`, `data/spectrogram-wav`, `model/mfcc-baseline`:
```
git checkout -b eda/label-stats
```

**Step 3: Do your work, then save it with commits.** Commit small and often, with a clear message:
```
git status                        # see what changed
git add notebooks/01_eda.ipynb
git commit -m "Add class count charts"
```
Add files by name (not `git add .`) so you do not commit something by accident.

**Step 4: Upload your branch.**
```
git push -u origin eda/label-stats
```
(`-u` is only needed the first time you push a new branch; after that `git push` is enough.)

**Step 5: Open a pull request.**
Go to the repo on GitHub. A yellow banner **"Compare & pull request"** appears. Click it, write 2-3 lines
(what you did and how you checked it), and click **Create pull request**. Add the lead as reviewer.

**Step 6: Review.** The lead reads your changes and either approves or leaves comments.
If changes are requested, edit your files, then `git add`, `git commit`, `git push` again. The same PR updates.
Reply to each comment so the lead knows it is fixed.

**Step 7: Merge.** After approval the lead clicks **Squash and merge**, and your branch is deleted.
Go back to Step 1 for your next task: `git checkout main` then `git pull`.

### If `main` moved while you were working
Bring your branch up to date:
```
git checkout main
git pull
git checkout your-branch-name
git merge main
```
If git reports a **merge conflict**, do not delete anything. Message the lead with a screenshot and we fix it together.

### What a good PR looks like
- One task per PR, small enough to review in 10 minutes.
- Description says what changed, how you tested it, and shows a chart or output if relevant.
- No data, generated files or personal paths in it.

---

## 4. Rules

1. **Never commit data or big files:** `.wav`, `.npy`, `.zip`, model weights (`.pt`, `.onnx`), or `.venv/`.
   They are already in `.gitignore`. If `git status` shows one of them, stop and ask.
2. **No personal paths** in code (like `C:\Users\you\Downloads\...`). Use paths relative to the project
   (`data/...`) or a command-line argument, so the code runs on everyone's machine.
3. **Reusable code goes in `src/`.** Notebooks (`notebooks/`) are for exploring and reporting, and they import from `src/`.
   Name notebooks `NN_topic.ipynb`, e.g. `01_eda.ipynb`.
4. **Settings live in `configs/default.yaml`**, not in code (sample rate, mel bins, seed, learning rate, ...).
   Do not change a shared setting without telling the group.
5. **Seed 42** everywhere, so results are reproducible and comparable.
6. **Follow the shared contracts** in the next section so everyone's pieces plug together.
7. **Do not force push** (`git push --force`) and do not rewrite history on shared branches.
8. **Ask early.** A 2-minute question in the group chat beats 3 days of being stuck.

---

## 5. Project layout

What exists today is marked with a tick. The rest is added step by step as the team builds it.

```
.github/CODEOWNERS         [x] every PR needs the lead's approval
.gitignore                 [x] keeps data, weights and .venv out of git
requirements.txt           [x] the Python libraries to install
configs/default.yaml       [x] shared settings (the single source of truth)
src/config.py              [x] loads configs/default.yaml, allows key=value overrides
src/data/                  [x] spectrogram.py, clean_spectrograms.py, labels.py, folds.py, dataset.py, augment.py
src/baseline_mfcc.py       [x] MFCC + Random Forest / Logistic Regression baseline (the score to beat)
src/models/factory.py      [x] build_model(name): any timm model, or our own via @register
src/models/custom_cnn.py   [x] small CNN from scratch ("custom_cnn")
src/models/sed.py          [x] CNN + attention, also says WHEN a species calls ("sed_effnet_b0")
src/models/panns.py        [x] PANNs CNN14 pretrained on AudioSet ("panns_cnn14")
src/train/                 [x] train.py (training loop, 5-fold CV), losses.py (BCE, focal)
src/eval/metrics.py        [x] micro / macro ROC-AUC, mAP
src/eval/gradcam.py        [x] Grad-CAM heatmaps (which part of the spectrogram the model used)
src/eval/compare.py        [x] results table, ensembles, per-species errors, F1 thresholds
src/run_all.py             [x] runs everything that is left (training, table, Grad-CAM, export) in one go
src/predict.py             [x] predict(audio_path) from PyTorch checkpoints, Kaggle submission file
src/export_onnx.py         [x] checkpoints -> one ONNX model (+ int8 comparison)
src/onnx_predict.py        [x] inference from the ONNX bundle (no torch)
api/main.py                [x] FastAPI: POST /predict, GET /health, UI at /ui
streamlit_app/             [x] Streamlit version of the demo (free hosting on Streamlit Community Cloud)
app/app.py                 [x] Gradio demo
Dockerfile                 [x] API + UI in one container
notebooks/                 [x] 01_eda.ipynb, colab_train.ipynb
tests/                     [x] pytest suite on fake data (no download needed)
data/                      not in git: the Kaggle download (see section 2)
```

### Train, export, serve (the whole path)
On Colab, one command does all of the training and reporting that is left (skips finished runs, saves to
Drive, never retrains PANNs unless asked): `python -m src.run_all --drive /content/drive/MyDrive/ADL`.
It trains the missing models and ablations, fills the results table below, makes the Grad-CAM pictures
and exports the best model, then zips the outputs into `finish_bundle.zip`. Preview it with `--dry-run`.
Deploy guide: [docs/deploy_hf_spaces.md](docs/deploy_hf_spaces.md). Slides and demo script:
[docs/presentation_outline.md](docs/presentation_outline.md).

The steps one by one:
```
python -m src.data.folds                      # data/folds.csv (committed, only if missing)
python -m src.data.spectrogram                # WAV -> data/processed/{train,test}/*.npy
python -m src.baseline_mfcc                   # baseline scores (needs only the MFCC files, 1.5 min on CPU)
python -m src.train.train train.fold=-1 run_name=effb0_cv     # 5-fold CV (use Colab: notebooks/colab_train.ipynb)
python -m src.eval.compare --ensemble effb0_cv sed_cv --per-class ensemble --write docs/results.md
python -m src.eval.gradcam --run outputs/effb0_cv --audio clip.wav --out cam.png
python -m src.predict --run outputs/effb0_cv --submission     # Kaggle CSV for the 1000 test clips
python -m src.export_onnx --run outputs/effb0_cv --out model  # ONNX bundle in ./model
uvicorn api.main:app --port 8000              # API: /docs, /health, /predict   UI: /ui
streamlit run streamlit_app/app.py            # the Streamlit demo (guide: docs/deploy_streamlit.md)
python -m app.app                             # or the Gradio UI alone (port 7860)
docker build -t bird-api . && docker run -p 8000:8000 bird-api
```
Call the API: `curl -F "file=@clip.wav" "http://localhost:8000/predict?top_k=5"`.
`pytest -q` runs all tests on fake data.

Notes
- The ONNX export averages all fold models into one model and checks that it matches PyTorch.
- The script also tries int8 quantization and prints size, speed and accuracy change. For EfficientNet-B0 it
  was **not** usable (probabilities changed by up to 0.96 and it was slower), so we deploy fp32.
- The Docker image needs `./model` (copy it in after `src.export_onnx`); it is not in git.
- For Hugging Face Spaces (Docker SDK), use this same Dockerfile and set the app port to 8000.

### Changing settings without editing the file
Any value in `configs/default.yaml` can be overridden for one run, in code:
```python
from src.config import load_config
cfg = load_config(overrides=["train.epochs=5", "model.name=resnet18"])
```

---

## 6. Shared conventions

Agreed by the team. Everyone's code must follow these.

| Item | Value |
|------|-------|
| Sample rate | 32000 Hz (matches PANNs; keeps the high-pitched insects) |
| Clip length | 5 s (clips are 1 to 5 s; shorter ones are padded). Spectrogram shape `(1, 128, 501)`: hop 320, n_fft 1024 |
| Mel bins | 128 |
| Seed | 42 |
| Cross-validation | 5-fold multi-label stratified, saved in `data/folds.csv` |
| Metric | ROC-AUC (micro, as on the Kaggle leaderboard; also macro AUC and mAP) |

**Contracts** (the function and data shapes each person's code must match):

| Piece | Contract |
|-------|----------|
| Spectrogram | `audio_to_spectrogram(path) -> float32 array (1, 128, T)`, saved as `data/processed/train/trainfile001.npy`, `data/processed/test/testfile0001.npy`, ... |
| Dataset | `BirdDataset[i] -> (spectrogram, 87-dim 0/1 label vector)` |
| Model | `model(x) -> 87 logits`; apply sigmoid to get probabilities |
| Prediction | `predict(audio_path) -> {species_name: probability}` |

---

## 7. Troubleshooting

| Problem | Cause and fix |
|---------|---------------|
| `403` / "Permission denied" when pushing | You have not accepted the invite, or you are logged in to a different GitHub account. Accept the invite; sign in with the invited account. |
| "remote: error: GH006 Protected branch update failed" | You tried to push to `main`. Create a branch (`git checkout -b area/task`) and push that. If you already committed on `main`: `git checkout -b my-branch`, then `git push -u origin my-branch`. |
| `fatal: unable to access ... error: 400` | The URL still has a placeholder like `<your-username>`. Replace it with the real value. Check with `git remote -v`. |
| `(.venv)` not shown / `ModuleNotFoundError` | The environment is not active. Run `.venv\Scripts\activate` in the project folder, then retry. |
| Activation blocked in PowerShell | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. |
| `ModuleNotFoundError: No module named 'src'` | Run the command from the project root (the folder containing `src/`). |
| `git status` shows `data/` or big files | They must stay out of git. Check `.gitignore`. Do not `git add` them. |
| "Please tell me who you are" on commit | Run the two `git config --global` commands from step 1.3. |
| Merge conflict | Do not delete anything. Send the lead a screenshot. |
| You committed a wrong or big file | Tell the lead before doing anything else, so it can be removed cleanly from history. |
| Want to undo the last commit but keep your changes | `git reset --soft HEAD~1` (only if you have not pushed it). |

---

## 8. Roadmap

| Week | Goal |
|------|------|
| 1 | EDA, spectrogram function, baseline score, training loop, repo set up (done except the baseline score) |
| 2 | Custom CNN, first transfer-learning model, metrics module |
| 3 | PANNs / sound event detection (SED), focal loss, augmentation experiments, Grad-CAM, start UI/API |
| 4 | Ensemble, ONNX, ablation table, deployment, README results table, slides, demo video |

Models, in increasing strength: MFCC + Random Forest baseline -> custom CNN -> EfficientNet / ResNet (ImageNet pretrained)
-> PANNs CNN14 (AudioSet pretrained) -> SED (CNN + attention) -> ensemble.

### Results
5-fold cross-validation on the 687 labelled clips, same folds and seed 42 for every model. Scores are
out-of-fold: each clip is predicted by a model that never saw it in training.

<!-- RESULTS:START -->
| model                                     |   micro_auc |   macro_auc |    map |
|:------------------------------------------|------------:|------------:|-------:|
| ensemble: effb0_cv + sed_cv + baseline_rf |      0.9427 |      0.9290 | 0.5475 |
| ensemble: effb0_cv + baseline_rf          |      0.9410 |      0.9278 | 0.5556 |
| effb0_cv                                  |      0.9344 |      0.9224 | 0.5158 |
| sed_cv                                    |      0.9324 |      0.9171 | 0.4719 |
| ab_mixup_cv                               |      0.9312 |      0.9213 | 0.4544 |
| baseline_rf                               |      0.9275 |      0.9121 | 0.5102 |
| ab_focal_cv                               |      0.9083 |      0.8943 | 0.3902 |
| baseline_lr                               |      0.8812 |      0.8630 | 0.3224 |
| custom_cnn_cv                             |      0.8799 |      0.8565 | 0.3080 |
| resnet18_cv                               |      0.8617 |      0.8458 | 0.2161 |
| ab_noaug_cv                               |      0.8434 |      0.8313 | 0.2929 |
| ab_heavyclean_cv                          |      0.8271 |      0.8057 | 0.3169 |
<!-- RESULTS:END -->

Run names: `baseline_rf` / `baseline_lr` = MFCC summary features + Random Forest / Logistic Regression;
`effb0_cv` = EfficientNet-B0 (ImageNet); `sed_cv` = EfficientNet-B0 + attention (sound event detection);
`panns_cv` = PANNs CNN14 (AudioSet, 20 epochs); `resnet18_cv`, `custom_cnn_cv` = ResNet18 and a small CNN
from scratch; `ab_*` = ablations of `effb0_cv` with one change each (`focal` loss, `mixup` 0.4, `noaug` = no
augmentation, `heavyclean` = the heavy spectrogram cleaning).
The table is regenerated by `python -m src.run_all` (or `python -m src.eval.compare --readme README.md`).

Not in the table (that run's outputs were not kept): **PANNs CNN14** (AudioSet-pretrained, 20 epochs)
scored micro AUC 0.8318, macro AUC 0.8264, mAP 0.2002. Its best epoch was 19 of 20, so it was probably
undertrained; we did not tune it further.

How to read it
- A sanity check with shuffled labels gives 0.48 and a "no audio" class-prior predictor gives 0.57, so the
  0.93 is real signal, and the MFCC baseline is a **high bar**.
- The pretrained CNN beats the baseline only slightly (+0.007 micro AUC), with no error bars on 687 clips.
  Averaging it with the baseline helps more, because they make different mistakes (+0.007 AUC and +0.04 mAP
  for `effb0 + baseline_rf`). The two ensembles are effectively tied (0.9427 vs 0.9410 micro AUC). Both were
  chosen before the final run, but after seeing the earlier scores, so they are slightly optimistic.
- **Ablations** (change vs `effb0_cv`, micro AUC 0.9344): no augmentation **-0.091**, heavy cleaning
  **-0.107**, focal loss -0.026, mixup -0.003 (no real change). Augmentation matters most: without it the
  model memorises the 550 training clips. Heavy cleaning removes real information, probably including the
  steady insect and frog sounds (the reason we kept it optional).
- ResNet18 (0.862) and the small custom CNN (0.880) end up below the baseline. With 687 clips, pretraining
  alone does not guarantee a gain; we did not investigate why ResNet18 is below the custom CNN.
- The weakest species (ensemble) are `Sylatr_song`, `Fricoe_call`, `Phycol_call`, `Lusmeg_call` and
  `Serser_call` (AUC 0.66 to 0.76, 10 to 18 clips each), mostly short calls.
- Caveat: clips may come from shared recording sessions, which can inflate scores.

### Grad-CAM
`docs/figures/` has Grad-CAM heatmaps for a bird, an insect and a frog clip (EfficientNet-B0, fold 0, for a
species that really is in the clip). The feature map is coarse, so the heatmaps are rough guides, and they do
not always sit on the call that is visible in the spectrogram. For the frog clip the hottest spot is at about
1.7 s, not on the strong call at the start. Do not read them as proof of what the model listens to.

### Demo note
The exported model averages the 5 fold models (82 MB, about 0.3 s per clip including the spectrogram on a
laptop CPU). It has seen the labelled training clips, so on those it looks far better than it really is
(51 of 52 correct on the first 60). For a fair demo use the test clips or new recordings.
