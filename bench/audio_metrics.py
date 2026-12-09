"""Pure-CPU audio quality, loudness (LUFS / True Peak), and spectral telemetry."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def _db(linear: float, floor: float = 1e-12) -> float:
    return float(20.0 * np.log10(max(abs(linear), floor)))


def ffprobe_info(path: str | Path) -> dict[str, Any]:
    """Read container/stream metadata via ffprobe without modifying the file."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration,size,bit_rate:stream=codec_name,sample_rate,channels,bits_per_sample",
        "-of",
        "json",
        str(path),
    ]
    raw = subprocess.check_output(cmd, text=True)
    data = json.loads(raw)
    stream = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}
    return {
        "codec_name": stream.get("codec_name"),
        "sample_rate": int(stream["sample_rate"]) if stream.get("sample_rate") else None,
        "channels": int(stream["channels"]) if stream.get("channels") else None,
        "duration_seconds": float(fmt["duration"]) if fmt.get("duration") else None,
        "size_bytes": int(fmt["size"]) if fmt.get("size") else None,
        "bit_rate": int(fmt["bit_rate"]) if fmt.get("bit_rate") else None,
    }


def ebur128_loudness(path: str | Path) -> dict[str, float | None]:
    """Compute ITU-R BS.1770 / EBU R128 integrated LUFS, LRA, and True Peak dBTP via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "info",
        "-nostats",
        "-i",
        str(path),
        "-af",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    text = proc.stderr + "\n" + proc.stdout
    idx = text.rfind("Summary:")
    summary = text[idx:] if idx != -1 else text

    def _find(pattern: str) -> float | None:
        m = re.search(pattern, summary)
        return float(m.group(1)) if m else None

    return {
        "integrated_lufs": _find(r"Integrated loudness:\s*\n\s*I:\s*([-\d.]+)\s*LUFS"),
        "threshold_lufs": _find(r"Integrated loudness:\s*\n.*\n\s*Threshold:\s*([-\d.]+)\s*LUFS"),
        "lra_lu": _find(r"Loudness range:\s*\n\s*LRA:\s*([-\d.]+)\s*LU"),
        "true_peak_dbtp": _find(r"True peak:\s*\n\s*Peak:\s*([-\d.]+)\s*dBFS"),
    }


def spectral_stats(samples: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Compute spectral centroid, rolloff, flatness, band energy ratios, and stereo stats."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_samples, n_ch = arr.shape
    mono = np.mean(arr, axis=1)

    rms = float(np.sqrt(np.mean(mono**2))) if n_samples else 0.0
    peak = float(np.max(np.abs(arr))) if n_samples else 0.0
    dc_offset = float(np.mean(mono)) if n_samples else 0.0
    clipping_fraction = float(np.mean(np.abs(arr) >= 0.9999)) if n_samples else 0.0
    non_silent = bool(rms > 1e-4 and peak > 1e-3 and np.isfinite(arr).all())

    # Stereo L/R Pearson correlation and side/mid energy ratio
    stereo_corr = None
    side_to_mid_db = None
    if n_ch >= 2 and n_samples > 0:
        l, r = arr[:, 0], arr[:, 1]
        l_std, r_std = np.std(l), np.std(r)
        if l_std > 1e-12 and r_std > 1e-12:
            stereo_corr = float(np.corrcoef(l, r)[0, 1])
        mid = 0.5 * (l + r)
        side = 0.5 * (l - r)
        mid_rms = float(np.sqrt(np.mean(mid**2)))
        side_rms = float(np.sqrt(np.mean(side**2)))
        side_to_mid_db = _db(side_rms / max(mid_rms, 1e-12))

    # Windowed STFT power spectrum averaged across time
    n_fft = 4096
    hop = 2048
    if n_samples < n_fft:
        padded = np.pad(mono, (0, n_fft - n_samples))
        frames = padded[None, :]
    else:
        num_frames = 1 + (n_samples - n_fft) // hop
        stride = mono.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            mono, shape=(num_frames, n_fft), strides=(hop * stride, stride)
        )
    window = np.hanning(n_fft)
    spec = np.fft.rfft(frames * window[None, :], axis=1)
    power = np.mean(np.abs(spec) ** 2, axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

    # Restrict spectral stats to audible [20 Hz, Nyquist]
    valid = freqs >= 20.0
    f_v = freqs[valid]
    p_v = np.maximum(power[valid], 1e-24)
    p_sum = float(np.sum(p_v))

    centroid_hz = float(np.sum(f_v * p_v) / p_sum)
    bandwidth_hz = float(np.sqrt(np.sum(((f_v - centroid_hz) ** 2) * p_v) / p_sum))
    cum = np.cumsum(p_v) / p_sum
    rolloff_85_hz = float(f_v[np.searchsorted(cum, 0.85)])
    rolloff_95_hz = float(f_v[np.searchsorted(cum, 0.95)])

    # Spectral flatness = geometric mean / arithmetic mean
    geo_mean = float(np.exp(np.mean(np.log(p_v))))
    arith_mean = float(np.mean(p_v))
    flatness = float(geo_mean / max(arith_mean, 1e-24))

    def _band_pct(lo: float, hi: float) -> float:
        mask = (f_v >= lo) & (f_v < hi)
        return round(float(np.sum(p_v[mask]) / p_sum * 100.0), 3)

    return {
        "finite": bool(np.isfinite(arr).all()),
        "non_silent": non_silent,
        "rms_linear": round(rms, 6),
        "rms_dbfs": round(_db(rms), 2),
        "sample_peak_linear": round(peak, 6),
        "sample_peak_dbfs": round(_db(peak), 2),
        "crest_factor_db": round(_db(peak) - _db(rms), 2) if rms > 0 else None,
        "dc_offset": round(dc_offset, 7),
        "clipping_fraction": round(clipping_fraction, 6),
        "stereo_correlation": round(stereo_corr, 4) if stereo_corr is not None else None,
        "side_to_mid_db": round(side_to_mid_db, 2) if side_to_mid_db is not None else None,
        "spectral_centroid_hz": round(centroid_hz, 1),
        "spectral_bandwidth_hz": round(bandwidth_hz, 1),
        "spectral_rolloff_85_hz": round(rolloff_85_hz, 1),
        "spectral_rolloff_95_hz": round(rolloff_95_hz, 1),
        "spectral_flatness": round(flatness, 6),
        "band_energy_pct": {
            "sub_bass_20_60hz": _band_pct(20.0, 60.0),
            "bass_60_250hz": _band_pct(60.0, 250.0),
            "low_mid_250_500hz": _band_pct(250.0, 500.0),
            "mid_500_2000hz": _band_pct(500.0, 2000.0),
            "high_mid_2000_6000hz": _band_pct(2000.0, 6000.0),
            "high_6000_16000hz": _band_pct(6000.0, 16000.0),
            "ultra_high_16000_24000hz": _band_pct(16000.0, 24001.0),
        },
    }


def analyze_audio_file(path: str | Path) -> dict[str, Any]:
    """Run complete CPU-only probe + EBU R128 + spectral analysis on an audio file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")
    probe = ffprobe_info(p)
    lufs = ebur128_loudness(p)
    try:
        samples, sr = sf.read(str(p), dtype="float32", always_2d=True)
    except Exception:
        # Fallback via ffmpeg PCM pipe for MP3 or formats libsndfile may lack
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(p),
            "-f",
            "f32le",
            "-ac",
            str(probe.get("channels") or 2),
            "pipe:1",
        ]
        raw = subprocess.check_output(cmd)
        sr = int(probe["sample_rate"] or 48000)
        ch = int(probe.get("channels") or 2)
        samples = np.frombuffer(raw, dtype="<f4").reshape(-1, ch)

    spec = spectral_stats(samples, sr)
    return {
        "file": str(p),
        "filename": p.name,
        "sample_rate": sr,
        "channels": int(samples.shape[1]),
        "num_samples": int(samples.shape[0]),
        "duration_seconds": round(float(samples.shape[0] / sr), 4),
        "size_bytes": p.stat().st_size,
        "codec": probe.get("codec_name"),
        **lufs,
        **spec,
    }


def convert_to_wav(src: str | Path, dst_wav: str | Path, sample_rate: int | None = None) -> Path:
    """Losslessly export audio to PCM 16-bit WAV (optionally resampling with ffmpeg)."""
    dst = Path(dst_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(src), "-ac", "2"]
    if sample_rate is not None:
        cmd += ["-ar", str(sample_rate)]
    cmd += ["-c:a", "pcm_s16le", str(dst)]
    subprocess.run(cmd, check=True)
    return dst
