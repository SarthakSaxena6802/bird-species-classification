"""Export a trained run as ONE ONNX model (all fold checkpoints averaged inside) + meta.json,
then quantize it to int8 and compare size, speed and output difference.

    python -m src.export_onnx --run outputs/effb0_cv                 # writes into the run folder
    python -m src.export_onnx --run outputs/effb0_cv --out model     # writes into ./model (for Docker)

Writes: model.onnx (fp32, outputs probabilities), model.int8.onnx (if quantization works), meta.json
(species names + audio settings, so the API needs no training code).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from omegaconf import OmegaConf
from onnxruntime.quantization import QuantType, quantize_dynamic

from src.data.spectrogram import n_frames
from src.predict import BirdPredictor


class Averaged(torch.nn.Module):
    """sigmoid of every fold model, averaged -> probabilities (B, num_classes).
    SED models also return per-time-step probabilities (B, T', num_classes) as a second output."""

    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)
        self.sed = all(hasattr(m, "frame_probs") for m in models)

    def forward(self, x):
        probs = torch.stack([torch.sigmoid(m(x)) for m in self.models]).mean(0)
        if self.sed:
            return probs, torch.stack([m.frame_probs(x) for m in self.models]).mean(0)
        return probs


def session(path):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def export_bundle(run_dir, out_dir=None):
    """Write model.onnx + meta.json; asserts ONNX matches PyTorch. Returns the output folder."""
    out = Path(out_dir or run_dir)
    out.mkdir(parents=True, exist_ok=True)
    predictor = BirdPredictor(run_dir)
    cfg = predictor.cfg
    model = Averaged(predictor.models).cpu().eval()
    x = torch.randn(2, 1, cfg.audio.n_mels, n_frames(cfg))

    names = ["probs", "frames"] if model.sed else ["probs"]
    torch.onnx.export(model, x[:1], str(out / "model.onnx"), input_names=["spec"],
                      output_names=names, dynamic_axes={n: {0: "batch"} for n in ["spec"] + names},
                      opset_version=17, dynamo=False)
    (out / "meta.json").write_text(json.dumps({
        "species": predictor.species, "audio": OmegaConf.to_container(cfg.audio)}))

    with torch.no_grad():
        expected = model(x)
    expected = [e.numpy() for e in (expected if model.sed else [expected])]
    got = session(out / "model.onnx").run(None, {"spec": x.numpy()})
    diff = max(float(np.abs(e - g).max()) for e, g in zip(expected, got))
    assert diff < 1e-4, f"ONNX output differs from PyTorch by {diff}"
    return out


def sample_input(cfg, n=16):
    """Real cached training spectrograms if present (meaningful for int8 accuracy), else noise."""
    files = sorted((Path(cfg.paths.processed_dir) / "train").glob("*.npy"))[:n]
    if files:
        return np.stack([np.load(f) for f in files]).astype(np.float32)
    return np.random.randn(n, 1, cfg.audio.n_mels, n_frames(cfg)).astype(np.float32)


def latency_ms(fn, runs=20):
    fn()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run", required=True, help="run folder with fold*.pt")
    p.add_argument("--out", default=None, help="output folder (default: the run folder)")
    args = p.parse_args()

    out = export_bundle(args.run, args.out)
    predictor = BirdPredictor(args.run)
    cfg = predictor.cfg
    batch = sample_input(cfg)
    x = batch[:1]
    rows = [("pytorch fp32", sum(f.stat().st_size for f in Path(args.run).glob("fold*.pt")),
             latency_ms(lambda: predictor.predict_batch(torch.from_numpy(x))), None)]

    fp32 = session(out / "model.onnx")
    ref = fp32.run(None, {"spec": batch})[0]
    rows.append(("onnx fp32", (out / "model.onnx").stat().st_size,
                 latency_ms(lambda: fp32.run(None, {"spec": x})), 0.0))

    try:
        quantize_dynamic(out / "model.onnx", out / "model.int8.onnx", weight_type=QuantType.QUInt8)
        q = session(out / "model.int8.onnx")
        diff = float(np.abs(q.run(None, {"spec": batch})[0] - ref).max())
        rows.append(("onnx int8", (out / "model.int8.onnx").stat().st_size,
                     latency_ms(lambda: q.run(None, {"spec": x})), diff))
    except Exception as e:  # shortcut: int8 is optional, some conv graphs do not quantize on CPU
        print(f"int8 quantization skipped: {e}")

    print(f"\n{'model':<14}{'size MB':>9}{'ms / clip':>11}{'max prob diff':>15}")
    for name, size, ms, diff in rows:
        print(f"{name:<14}{size / 1e6:>9.1f}{ms:>11.1f}{'' if diff is None else f'{diff:>15.4f}'}")
    print(f"\nSaved in {out}. The API uses model.onnx (fp32).")
    if len(rows) == 3 and rows[2][3] > 0.05:
        print(f"WARNING: int8 changes probabilities by up to {rows[2][3]:.2f} on real clips, "
              "so do not deploy it for this model (dynamic int8 breaks this conv net).")


if __name__ == "__main__":
    main()
