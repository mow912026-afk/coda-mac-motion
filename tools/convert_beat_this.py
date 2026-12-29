#!/usr/bin/env python3
# Convert CPJKU/beat_this checkpoints to compiled CoreML .mlmodelc bundles.
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn

os.environ.setdefault("OMP_NUM_THREADS", "4")
torch.set_num_threads(4)

from beat_this.inference import load_model
from beat_this.preprocessing import LogMelSpect
from beat_this.model.postprocessor import Postprocessor


class CoreMLWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, dict):
            b, d = out["beat"], out["downbeat"]
        elif isinstance(out, (tuple, list)):
            b, d = out[0], out[1]
        else:
            b, d = out[..., 0], out[..., 1]
        return torch.sigmoid(b.float()), torch.sigmoid(d.float())


def export_fixture(out_dir="fixture"):
    os.makedirs(out_dir, exist_ok=True)
    sr = 22050
    dur = 8.0
    n = int(sr * dur)
    rng = np.random.default_rng(12345)
    t = np.arange(n, dtype=np.float64) / sr
    sig = (
        0.30 * np.sin(2 * np.pi * 110.0 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t))
        + 0.20 * np.sin(2 * np.pi * 440.0 * t)
        + 0.15 * np.sin(2 * np.pi * 1760.0 * t + 0.3)
        + 0.10 * np.sin(2 * np.pi * (500.0 + 120.0 * np.sin(2 * np.pi * 0.7 * t)) * t)
        + 0.04 * rng.standard_normal(n)
    )
    for k in range(16, n - 16, int(sr * 0.42)):
        sig[k:k + 16] += 0.8 * np.hanning(16)
    pcm = np.clip(sig, -1.0, 1.0).astype("<f4")
    pcm.tofile(os.path.join(out_dir, "fixture_input_f32le.bin"))

    spect_op = LogMelSpect(device="cpu")
    with torch.inference_mode():
        mel = spect_op(torch.from_numpy(pcm)).detach().cpu().numpy()
    mel = np.asarray(mel, dtype="<f4")
    print(f"[fixture] pcm samples={n}, mel shape={mel.shape}, min={mel.min():.4f}, max={mel.max():.4f}, mean={mel.mean():.4f}")
    assert mel.ndim == 2 and mel.shape[1] == 128, f"Unexpected mel shape {mel.shape}"
    mel.tofile(os.path.join(out_dir, "fixture_mel_ref_f32le.bin"))
    meta = {
        "sampleRate": sr,
        "samples": n,
        "frames": int(mel.shape[0]),
        "melBins": 128,
        "melMin": float(mel.min()),
        "melMax": float(mel.max()),
        "melMean": float(mel.mean()),
    }
    with open(os.path.join(out_dir, "fixture_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("[fixture] meta:", meta)


def split_starts(total, chunk_size=1500, border=6):
    if total <= chunk_size - 2 * border:
        return [-border]
    starts = list(range(-border, total - border, chunk_size - 2 * border))
    starts[-1] = total - (chunk_size - border)
    return starts


def infer_full_pytorch(wrapper, spect):
    total = spect.shape[0]
    beat_full = np.full((total,), -1.0, dtype=np.float32)
    down_full = np.full((total,), -1.0, dtype=np.float32)
    starts = split_starts(total)
    wrapper.eval()
    with torch.inference_mode():
        for st in starts:
            chunk = np.zeros((1500, 128), dtype=np.float32)
            for r in range(1500):
                src = st + r
                if 0 <= src < total:
                    chunk[r] = spect[src]
            bp, dp = wrapper(torch.from_numpy(chunk).unsqueeze(0))
            bp = bp[0].cpu().numpy()
            dp = dp[0].cpu().numpy()
            lo = max(0, st + 6)
            hi = min(total, st + 1500 - 6)
            if hi > lo:
                beat_full[lo:hi] = bp[(lo - st - 6):(hi - st - 6)]
                down_full[lo:hi] = dp[(lo - st - 6):(hi - st - 6)]
    return beat_full, down_full


def infer_full_coreml(mlmodel, spect):
    total = spect.shape[0]
    beat_full = np.full((total,), -1.0, dtype=np.float32)
    down_full = np.full((total,), -1.0, dtype=np.float32)
    starts = split_starts(total)
    for st in starts:
        chunk = np.zeros((1500, 128), dtype=np.float32)
        for r in range(1500):
            src = st + r
            if 0 <= src < total:
                chunk[r] = spect[src]
        pred = mlmodel.predict({"spectrogram": chunk.reshape(1, 1500, 128)})
        if "beat_prob" in pred and "downbeat_prob" in pred:
            bp = np.asarray(pred["beat_prob"], dtype=np.float32).reshape(-1)
            dp = np.asarray(pred["downbeat_prob"], dtype=np.float32).reshape(-1)
        else:
            vals = [np.asarray(v, dtype=np.float32).reshape(-1) for k, v in sorted(pred.items())]
            assert len(vals) == 2 and vals[0].shape[0] == 1500, f"Unexpected pred keys/shapes: {[(k, np.asarray(v).shape) for k, v in pred.items()]}"
            bp, dp = vals[0], vals[1]
        lo = max(0, st + 6)
        hi = min(total, st + 1500 - 6)
        if hi > lo:
            beat_full[lo:hi] = bp[(lo - st - 6):(hi - st - 6)]
            down_full[lo:hi] = dp[(lo - st - 6):(hi - st - 6)]
    return beat_full, down_full


def make_music_signal(dur_sec=75, sr=22050):
    rng = np.random.default_rng(777)
    n = sr * dur_sec
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n, dtype=np.float64)
    beat_s = 0.5
    for b in np.arange(0, dur_sec, beat_s):
        i0 = int(b * sr)
        ln = min(int(0.16 * sr), n - i0)
        if ln <= 0:
            break
        tt = np.arange(ln) / sr
        kick = 0.8 * np.sin(2 * np.pi * (60 + 90 * np.exp(-tt * 40)) * tt) * np.exp(-tt * 22)
        sig[i0:i0 + ln] += kick
        if int(round(b / beat_s)) % 2 == 1:
            ln2 = min(int(0.12 * sr), n - i0)
            tt2 = np.arange(ln2) / sr
            sig[i0:i0 + ln2] += 0.45 * rng.standard_normal(ln2) * np.exp(-tt2 * 30)
        for sub in (0.125, 0.25, 0.375):
            i1 = int((b + sub) * sr)
            if i1 < n:
                ln3 = min(int(0.03 * sr), n - i1)
                tt3 = np.arange(ln3) / sr
                sig[i1:i1 + ln3] += 0.12 * rng.standard_normal(ln3) * np.exp(-tt3 * 100)
        sig[i0:i0 + ln] += 0.3 * np.sin(2 * np.pi * (55 if int(b) % 2 == 0 else 65.4) * np.arange(ln) / sr)
    for f in (261.6, 329.6, 392.0, 440.0):
        sig += 0.06 * np.sin(2 * np.pi * f * t)
    return np.clip(sig, -1.0, 1.0).astype(np.float32)


def prob_to_logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1.0 - p))


def convert_one(tag, ckpt_path, out_name):
    print(f"\n========== Converting {tag} -> {out_name} ==========", flush=True)
    t0 = time.time()
    model = load_model(checkpoint_path=ckpt_path, device="cpu")
    model.eval()
    wrapper = CoreMLWrapper(model)
    example = torch.randn(1, 1500, 128, dtype=torch.float32)
    with torch.inference_mode():
        bp, dp = wrapper(example)
        print(f"[{tag}] wrapper out shapes: {bp.shape}, {dp.shape}", flush=True)
        traced = torch.jit.trace(wrapper, example, strict=True)
    print(f"[{tag}] traced ok in {time.time() - t0:.1f}s", flush=True)

    import coremltools as ct
    mlpackage = f"build/{out_name}.mlpackage"
    os.makedirs("build", exist_ok=True)
    ct_model = ct.convert(
        traced,
        source="pytorch",
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        inputs=[ct.TensorType(name="spectrogram", shape=(1, 1500, 128), dtype=np.float32)],
        outputs=[
            ct.TensorType(name="beat_prob", dtype=np.float32),
            ct.TensorType(name="downbeat_prob", dtype=np.float32),
        ],
    )
    ct_model.save(mlpackage)
    print(f"[{tag}] saved mlpackage: {mlpackage} ({time.time() - t0:.1f}s)", flush=True)

    compiled_dir = f"build/compiled_{tag}"
    os.makedirs(compiled_dir, exist_ok=True)
    r = subprocess.run(
        ["xcrun", "coremlcompiler", "compile", mlpackage, compiled_dir],
        capture_output=True, text=True
    )
    print(f"[{tag}] coremlcompiler rc={r.returncode}\n{r.stdout}\n{r.stderr}", flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"coremlcompiler failed for {tag}")
    mlmodelc = os.path.join(compiled_dir, f"{out_name}.mlmodelc")
    assert os.path.isdir(mlmodelc), f"missing compiled bundle {mlmodelc}"

    import coremltools
    loaded = coremltools.models.MLModel(mlmodelc, compute_units=coremltools.ComputeUnit.CPU_ONLY)
    sig = make_music_signal(dur_sec=75)
    spect_op = LogMelSpect(device="cpu")
    with torch.inference_mode():
        mel = spect_op(torch.from_numpy(sig)).cpu().numpy().astype(np.float32)
    t1 = time.time()
    bp_pt, dp_pt = infer_full_pytorch(wrapper, mel)
    t_pt = time.time() - t1
    t1 = time.time()
    bp_cm, dp_cm = infer_full_coreml(loaded, mel)
    t_cm = time.time() - t1

    max_diff = max(float(np.max(np.abs(bp_pt - bp_cm))), float(np.max(np.abs(dp_pt - dp_cm))))
    corr_b = float(np.corrcoef(bp_pt, bp_cm)[0, 1])
    corr_d = float(np.corrcoef(dp_pt, dp_cm)[0, 1])

    postp = Postprocessor(type="minimal", fps=50)
    bt_pt, db_pt = postp(prob_to_logit(bp_pt), prob_to_logit(dp_pt))
    bt_cm, db_cm = postp(prob_to_logit(bp_cm), prob_to_logit(dp_cm))
    print(f"[{tag}] PT infer time for 75s audio: {t_pt:.2f}s | CoreML CPU_ONLY infer time: {t_cm:.2f}s", flush=True)
    print(f"[{tag}] max_abs_diff={max_diff:.5f}, beat corr={corr_b:.6f}, downbeat corr={corr_d:.6f}", flush=True)
    print(f"[{tag}] beats PT={len(bt_pt)} CM={len(bt_cm)} | downbeats PT={len(db_pt)} CM={len(db_cm)}", flush=True)
    print(f"[{tag}] first 16 CM beats: {np.round(bt_cm[:16], 3).tolist()}", flush=True)
    print(f"[{tag}] first 8 CM downbeats: {np.round(db_cm[:8], 3).tolist()}", flush=True)

    if len(bt_cm) > 10:
        ibi = np.diff(bt_cm[10:-10])
        med_ibi = float(np.median(ibi))
        print(f"[{tag}] median inter-beat interval={med_ibi:.4f}s -> {60.0 / med_ibi:.2f} BPM (expected ~120)", flush=True)

    assert max_diff < 0.05, f"CoreML divergence too large: {max_diff}"
    assert corr_b > 0.99 and corr_d > 0.98, f"Correlation too low: {corr_b}, {corr_d}"

    zip_out = f"{out_name}-mlmodelc.zip"
    subprocess.run(["ditto", "-c", "-k", mlmodelc, zip_out], check=True)
    zsize = os.path.getsize(zip_out)
    print(f"[{tag}] wrote {zip_out} ({zsize} bytes)", flush=True)


if __name__ == "__main__":
    export_fixture("fixture")
    convert_one("small0", "weights/small0.ckpt", "BeatThisSmall0")
    convert_one("final0", "weights/final0.ckpt", "BeatThisFinal0")
    print("\nALL CONVERSIONS AND CHECKS PASSED", flush=True)
