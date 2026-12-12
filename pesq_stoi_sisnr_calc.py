#!/usr/bin/env python3
import argparse
import os
import sys
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import (
    resample_poly,
    correlate,
    butter,
    sosfiltfilt,
)

# Metrics
from pystoi.stoi import stoi
from pesq import pesq  # WB-PESQ: pesq(fs, ref, deg, 'wb')

TARGET_SR = 16000
HIGHPASS_CUTOFF_HZ = 70.0
HIGHPASS_ORDER = 4


def si_snr(ref: np.ndarray, est: np.ndarray, eps: float = 1e-8) -> float:
    """
    Scale-Invariant SNR (in dB). Not symmetric: si_snr(ref, est).
    We remove DC to avoid bias on long windows with small signals.
    """
    ref = ref - np.mean(ref)
    est = est - np.mean(est)
    ref_energy = np.sum(ref**2) + eps
    alpha = np.dot(est, ref) / ref_energy  # projection of est on ref
    s_target = alpha * ref
    e_noise = est - s_target
    return 10.0 * np.log10((np.sum(s_target**2) + eps) / (np.sum(e_noise**2) + eps))


def apply_highpass(
    x: np.ndarray,
    sr: int,
    cutoff_hz: float = HIGHPASS_CUTOFF_HZ,
    order: int = HIGHPASS_ORDER,
) -> np.ndarray:
    """
    Apply a zero-phase Butterworth high-pass filter.
    Used optionally to remove very low-frequency content below the cutoff.
    """
    if cutoff_hz <= 0:
        return x.astype(np.float32)

    nyquist = 0.5 * sr
    if cutoff_hz >= nyquist:
        raise ValueError(f"High-pass cutoff must be below Nyquist ({nyquist} Hz), got {cutoff_hz} Hz.")

    sos = butter(order, cutoff_hz, btype="highpass", fs=sr, output="sos")
    y = sosfiltfilt(sos, x, padtype=None)
    return y.astype(np.float32)


def align_by_sisnr_valid(a: np.ndarray, b: np.ndarray):
    """Find the highest SI-SNR placement of the shorter signal inside the longer one."""
    long, short = (a, b) if len(a) >= len(b) else (b, a)
    size = len(short)
    best, start = -np.inf, 0
    for offset in range(len(long) - size + 1):
        score = si_snr(short, long[offset : offset + size])
        if score > best:
            best, start = score, offset
    aligned = long[start : start + size].astype(np.float32)
    short = short.astype(np.float32)
    if len(a) >= len(b):
        return aligned, short, -start, float(best)
    return short, aligned, start, float(best)


def load_audio_mono_16k(path: str, target_sr: int = TARGET_SR) -> np.ndarray:
    """Downmix in soundfile's default float64 precision before rounding to float32."""
    data, sr = sf.read(path)
    if data.ndim == 2:
        data = data.mean(axis=1)
    data = np.clip(data.astype(np.float32), -1.0, 1.0)
    if sr != target_sr:
        data = resample_poly(data, target_sr, sr).astype(np.float32)
    return data


def align_by_xcorr_trim(a: np.ndarray, b: np.ndarray):
    """Trim to the shared interval. A positive lag means a lags b."""
    # Keep the longer signal first to preserve FFT rounding and tie order.
    long, short = (a, b) if len(a) >= len(b) else (b, a)
    corr = correlate(long, short, mode="full", method="fft")
    lag = int(np.argmax(corr)) - (len(short) - 1)
    if len(a) < len(b):
        lag = -lag
    a = a[max(0, lag) :]
    b = b[max(0, -lag) :]
    overlap = min(len(a), len(b))
    return a[:overlap].astype(np.float32), b[:overlap].astype(np.float32), lag


def compute_metrics(clean: np.ndarray, noisy: np.ndarray, sr: int = TARGET_SR):
    """Compute STOI and WB-PESQ on aligned, equal-length, mono, 16k signals (float in [-1,1])."""
    s_val = stoi(clean, noisy, sr, extended=False)
    p_val = pesq(sr, clean, noisy, "wb")
    return float(s_val), float(p_val)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Align enhanced/clean audio via SciPy cross-correlation, then compute SI-SNR, "
            "STOI, and WB-PESQ on the overlapped region."
        )
    )
    parser.add_argument("csv", help="Path to metadata CSV containing enhanced_path and clean_path")
    parser.add_argument(
        "--out",
        default=None,
        help="Output CSV filename or path (default: results.csv next to the metadata CSV)",
    )
    parser.add_argument(
        "--enable-highpass",
        action="store_true",
        help=(
            "Apply a 70 Hz high-pass filter to both clean and enhanced signals "
            "before alignment and metric calculation (default: disabled)."
        ),
    )
    args = parser.parse_args()

    meta_path = os.path.abspath(args.csv)
    if not os.path.exists(meta_path):
        print(f"metadata CSV not found: {meta_path}", file=sys.stderr)
        sys.exit(1)

    base_dir = os.path.dirname(meta_path)
    out_path = args.out or "results.csv"
    if not os.path.dirname(out_path):
        out_path = os.path.join(base_dir, out_path)

    df = pd.read_csv(meta_path)
    required_cols = {"enhanced_path", "clean_path"}
    if not required_cols.issubset(set(df.columns)):
        print(f"CSV must contain columns: {required_cols}", file=sys.stderr)
        sys.exit(1)

    def load(relative, label):
        path = os.path.normpath(os.path.join(base_dir, relative))
        if not os.path.exists(path):
            raise FileNotFoundError(f"{label} not found: {path}")
        audio = load_audio_mono_16k(path)
        return apply_highpass(audio, TARGET_SR) if args.enable_highpass else audio

    columns = [
        "enhanced_path",
        "clean_path",
        "aligned_lag_samples",
        "overlap_seconds",
        "si_snr_db",
        "stoi",
        "wb_pesq",
        "error",
    ]
    results = []
    for enhanced_path, clean_path in df[columns[:2]].astype(str).itertuples(index=False, name=None):
        row = dict(enhanced_path=enhanced_path, clean_path=clean_path, error="")
        try:
            noisy = load(enhanced_path, "Mixture")
            clean = load(clean_path, "Clean")
            if not noisy.size or not clean.size:
                raise ValueError("Empty audio after load/resample")
            clean, noisy, lag = align_by_xcorr_trim(clean, noisy)
            row["aligned_lag_samples"] = lag
            row["overlap_seconds"] = round(len(clean) / TARGET_SR, 6)
            if len(clean) < TARGET_SR // 2:
                raise ValueError("Aligned overlap too short for metrics (<0.5 s).")
            row["si_snr_db"] = round(float(si_snr(clean, noisy)), 6)
            row["stoi"], row["wb_pesq"] = compute_metrics(clean, noisy)
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
        results.append(row)

    pd.DataFrame(results, columns=columns).to_csv(out_path, index=False)
    print(f"Wrote {len(results)} rows to: {out_path}")


if __name__ == "__main__":
    main()
