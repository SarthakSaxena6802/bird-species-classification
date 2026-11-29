# Presentation outline and demo-video script

A ready-made 12-slide deck built from this outline is in `docs/presentation.pptx` (editable, native charts, speaker notes on every slide). The outline below stays as the reference for what each slide says. Add your team names on the title slide.

Fill every `[ ]` with the final numbers from the README results table after `python -m src.run_all`.
Everything else below is already true for this project.

## Slides (about 12, 10 minutes)

1. **Title.** Multi-label bird species classification from audio (NIPS4B 2013). Team and roles.
2. **The problem.** A microphone in a forest; which of 87 animals (77 birds, 9 insects, 1 frog) are calling?
   A clip can hold several or none. Score: ROC-AUC. Show one real spectrogram.
3. **Why it is hard.** Only 687 labelled clips; 7 to 20 clips per species; 100 clips have no animal; weak
   labels (we know *which* species, not *when*); noisy recordings. (From the EDA notebook charts.)
4. **Pipeline.** Audio -> spectrogram -> model -> 87 probabilities -> explanation -> API -> UI -> Docker.
   One diagram.
5. **Data preparation.** 5 s clips at 32 kHz, 128 mel bins, exact-zero padding, 5-fold multi-label
   stratified split (every species in every fold). Show the before/after cleaning pictures.
6. **Baseline.** MFCC summary features + Random Forest: micro AUC **0.9275**. Sanity checks: shuffled labels
   0.48, no-audio prior 0.57, so the signal is real and the bar is high.
7. **Models.** EfficientNet-B0 (ImageNet), SED (attention), PANNs (AudioSet), ResNet18, custom CNN.
   Transfer learning in one sentence.
8. **Results table.** Paste the README table. Key points: EfficientNet 0.9344 vs baseline 0.9275 (small gain,
   no error bars); ensemble 0.9410, mAP 0.5556 vs 0.5158 (different mistakes); PANNs 0.8318, still improving
   at epoch 19 so probably undertrained. [ ] ResNet18, custom CNN.
9. **Ablation.** What helped and what did not: focal loss [ ], mixup [ ], no augmentation [ ], heavy
   cleaning [ ]. One sentence each on why.
10. **Explanation.** Grad-CAM heatmaps (bird, insect, frog in `docs/figures/`). Does the model look at the
    call or at background? Weakest species: short calls with 10 to 18 clips (Fricoe_call, Lusmeg_call,
    Phycol_call, Serser_call, Parmaj_call).
11. **Deployment.** ONNX (the 5 fold models averaged into one: 82 MB, about 100 ms per clip on a Colab CPU; one fold alone
    is 16.5 MB and about 10 to 20 ms), int8 tried and **rejected** (changed the outputs by up to 0.82 and was
    about 3x slower), FastAPI `/predict` and `/health`, Gradio UI, Docker. The demo runs locally, and as a Streamlit
    app on Streamlit Community Cloud (docs/deploy_streamlit.md).
12. **Limits and next steps.** Clips may share recording sessions (scores may be optimistic); no error bars;
    ensemble chosen after seeing scores; PANNs not tuned; test set scored only on Kaggle. Next: more
    seeds for error bars, tune PANNs, per-species thresholds, Grad-CAM in the UI.

## Demo video script (3 minutes)

| Time | Show | Say |
|---|---|---|
| 0:00 | Title and the problem slide | "This detects which birds, insects and frogs are calling in a short forest recording." |
| 0:20 | The live Space (or `docker run`), upload a training clip | "I upload a clip. The model returns 87 probabilities, one per species." |
| 0:50 | Spectrogram and top-10 bars | "The picture is the sound over time. The bars are the most likely species." |
| 1:20 | A clip with two species | "A clip can have several species, so each species is its own yes/no question." |
| 1:45 | The SED timeline (if the deployed model is SED) | "This shows roughly when each species is calling." |
| 2:00 | `/docs`, run `/predict` with curl or the page | "The same model is a REST API, so any app can use it." |
| 2:20 | Results table slide | "A simple baseline scores 0.93; our pretrained CNN plus the baseline reaches 0.94." |
| 2:40 | Grad-CAM image | "The heatmap shows which part of the sound the model used." |
| 2:55 | Closing slide | "Code, Docker image and results are in the repo." |

Record with the browser's screen recorder or OBS. Use a clip the model gets right (check its `top` result
before recording) and say plainly that the model is not perfect.
