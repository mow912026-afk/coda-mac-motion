#!/usr/bin/env python3
# Convert CPJKU/beat_this checkpoints to CoreML .mlpackage on Linux (CPU).
# Exports .mlpackage zips + PyTorch reference tensors for on-device M1 verification.
import json
import os
import shutil
import time
import zipfile

import numpy as np
import torch
import torch.nn as nn

os.environ.setdefault("OMP_NUM_THREADS", "2")
torch.set_num_threads(2)

from beat_this.inference import load_model
from beat_this.preprocessing import LogMelSpect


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
    print(f"[fixture] pcm={n} mel={mel.shape} min={mel.min():.4f} max={mel.max():.4f}", flush=True)
    assert mel.ndim == 2 and mel.shape[1] == 128, f"Unexpected mel shape {mel.shape}"
    mel.tofile(os.path.join(out_dir, "fixture_mel_ref_f32le.bin"))
    meta = {
        "sampleRate": sr, "samples": n, "frames": int(mel.shape[0]), "melBins": 128,
        "melMin": float(mel.min()), "melMax": float(mel.max()), "melMean": float(mel.mean()),
    }
    with open(os.path.join(out_dir, "fixture_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # Single-chunk reference input (1500 x 128) from 120 BPM synthetic music
    music = make_music_signal(75, sr)
    with torch.inference_mode():
        mmel = spect_op(torch.from_numpy(music)).detach().cpu().numpy().astype(np.float32)
    start_frame = 100
    chunk_mel = np.zeros((1500, 128), dtype=np.float32)
    avail = min(1500, max(0, mmel.shape[0] - start_frame))
    chunk_mel[:avail] = mmel[start_frame:start_frame + avail]
    chunk_mel.tofile(os.path.join(out_dir, "model_chunk_input_f32le.bin"))
    return chunk_mel, spect_op, music


def zip_dir_contents_of_mlpackage(mlpackage_path, zip_out):
    # zip contains top-level directory named <out_name>.mlpackage/...
    folder_name = os.path.basename(mlpackage_path.rstrip("/"))
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, dirs, files in os.walk(mlpackage_path):
            for fn in sorted(files):
                full = os.path.join(root, fn)
                rel_inside = os.path.relpath(full, mlpackage_path)
                arc = f"{folder_name}/{rel_inside.replace(os.sep, '/')}"
                zf.write(full, arcname=arc)
    print(f"wrote {zip_out} ({os.path.getsize(zip_out)} bytes)", flush=True)


def convert_one(tag, ckpt_path, out_name, chunk_mel, fixture_dir):
    print(f"\n========== Converting {tag} -> {out_name} ==========", flush=True)
    t0 = time.time()
    model = load_model(checkpoint_path=ckpt_path, device="cpu")
    model.eval()
    wrapper = CoreMLWrapper(model)

    with torch.inference_mode():
        bp_pt, dp_pt = wrapper(torch.from_numpy(chunk_mel).unsqueeze(0))
    bp_pt = bp_pt[0].cpu().numpy().astype(np.float32).reshape(-1)
    dp_pt = dp_pt[0].cpu().numpy().astype(np.float32).reshape(-1)
    print(f"[{tag}] PT chunk out shapes: {bp_pt.shape}, {dp_pt.shape}", flush=True)
    assert bp_pt.shape[0] == 1500 and dp_pt.shape[0] == 1500
    # Explicitly named per tag to avoid name clash
    bp_pt.tofile(os.path.join(fixture_dir, f"ref_{tag}_beat_f32le.bin"))
    dp_pt.tofile(os.path.join(fixture_dir, f"ref_{tag}_down_f32le.bin"))

    with torch.inference_mode():
        traced = torch.jit.trace(wrapper, torch.from_numpy(chunk_mel).unsqueeze(0), strict=True)
    print(f"[{tag}] traced ok in {time.time() - t0:.1f}s", flush=True)

    import coremltools as ct
    mlpackage = f"build/{out_name}.mlpackage"
    os.makedirs("build", exist_ok=True)
    if os.path.exists(mlpackage):
        shutil.rmtree(mlpackage)

    # Linux has no CoreML framework for model validation during convert; disable validation safely
    try:
        ct_model = ct.convert(
            traced,
            source="pytorch",
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
            compute_units="cpu_only",
            inputs=[ct.TensorType(name="spectrogram", shape=(1, 1500, 128), dtype=np.float32)],
            outputs=[
                ct.TensorType(name="beat_prob", dtype=np.float32),
                ct.TensorType(name="downbeat_prob", dtype=np.float32),
            ],
            skip_model_load=True,
        )
    except TypeError as e:
        print(f"[{tag}] skip_model_load kw not accepted ({e}), retrying without it", flush=True)
        ct_model = ct.convert(
            traced,
            source="pytorch",
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
            compute_units="cpu_only",
            inputs=[ct.TensorType(name="spectrogram", shape=(1, 1500, 128), dtype=np.float32)],
            outputs=[
                ct.TensorType(name="beat_prob", dtype=np.float32),
                ct.TensorType(name="downbeat_prob", dtype=np.float32),
            ],
        )
    ct_model.save(mlpackage)
    print(f"[{tag}] saved mlpackage {mlpackage} ({time.time() - t0:.1f}s total)", flush=True)
    assert os.path.isfile(os.path.join(mlpackage, "Manifest.json")), "mlpackage missing Manifest.json"
    zip_out = f"{out_name}-mlpackage.zip"
    zip_dir_contents_of_mlpackage(mlpackage, zip_out)
    print(f"[{tag}] DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    t_start = time.time()
    chunk_mel, spect_op, music = export_fixture("fixture")
    convert_one("small0", "weights/small0.ckpt", "BeatThisSmall0", chunk_mel, "fixture")
    convert_one("final0", "weights/final0.ckpt", "BeatThisFinal0", chunk_mel, "fixture")
    print(f"\nALL LINUX CONVERSIONS FINISHED in {time.time() - t_start:.1f}s", flush=True)
